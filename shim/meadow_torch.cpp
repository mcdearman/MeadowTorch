#include "meadow_torch.h"

#include <torch/torch.h>
#include <ATen/autocast_mode.h>
#include <ATen/detail/MPSHooksInterface.h>

// stb_image and stb_image_write, compiled in here and kept private to the
// shim; they are theirs, so their warnings are not ours.
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "third_party/stb/stb_image.h"
#include "third_party/stb/stb_image_write.h"
#pragma GCC diagnostic pop

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct mt_tensor_s {
  torch::Tensor t;
  // Index of the scope that owns the handle, or -1 if none does.
  int64_t scope;
};

struct mt_optim_s {
  std::unique_ptr<torch::optim::Optimizer> o;
};

struct weight_entry {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
};

struct mt_weights_writer_s {
  std::vector<std::pair<std::string, torch::Tensor>> tensors;
};

struct mt_weights_s {
  std::string path;
  // Where tensor data starts in the file: after the length and the header.
  uint64_t data_start = 0;
  std::vector<weight_entry> entries;
  std::unordered_map<std::string, size_t> index;
};

namespace {

thread_local std::string last_error;
thread_local bool has_error = false;
std::atomic<int64_t> live_tensors{0};
// Handles made while a scope is open belong to the innermost one and are freed
// when it exits, unless freed or kept first.
thread_local std::vector<std::unordered_set<mt_tensor>> scopes;

// What mt_autocast_enter changed, to put back on the matching exit.
struct autocast_saved {
  at::DeviceType device;
  bool enabled;
  at::ScalarType dtype;
};
thread_local std::vector<autocast_saved> autocasts;

void set_error(const char *what) {
  last_error = what;
  has_error = true;
}

// Run `body`, turning any C++ exception into a recorded error and `fallback`.
template <typename R, typename F> R guard(R fallback, F &&body) {
  try {
    return body();
  } catch (const c10::Error &e) {
    // what() carries a C++ backtrace, which is noise on the Meadow side.
    set_error(e.what_without_backtrace());
  } catch (const std::exception &e) {
    set_error(e.what());
  } catch (...) {
    set_error("unknown C++ exception");
  }
  return fallback;
}

template <typename F> void guard_void(F &&body) {
  guard<int>(0, [&] {
    body();
    return 0;
  });
}

mt_tensor wrap(torch::Tensor t) {
  live_tensors.fetch_add(1);
  auto *h = new mt_tensor_s{std::move(t), static_cast<int64_t>(scopes.size()) - 1};
  if (h->scope >= 0) scopes.back().insert(h);
  return h;
}

template <typename F> mt_tensor guard_tensor(F &&body) {
  return guard<mt_tensor>(nullptr, [&] { return wrap(body()); });
}

const torch::Tensor &get(mt_tensor t) {
  if (t == nullptr) throw std::invalid_argument("null tensor handle");
  return t->t;
}

torch::Dtype dtype_of(int64_t code) {
  switch (code) {
  case MT_FLOAT32: return torch::kFloat32;
  case MT_FLOAT64: return torch::kFloat64;
  case MT_INT64: return torch::kInt64;
  case MT_BOOL: return torch::kBool;
  case MT_UINT8: return torch::kUInt8;
  case MT_BFLOAT16: return torch::kBFloat16;
  case MT_FLOAT16: return torch::kFloat16;
  }
  throw std::invalid_argument("unknown dtype code " + std::to_string(code));
}

int64_t dtype_code(torch::Dtype d) {
  switch (d) {
  case torch::kFloat32: return MT_FLOAT32;
  case torch::kFloat64: return MT_FLOAT64;
  case torch::kInt64: return MT_INT64;
  case torch::kBool: return MT_BOOL;
  case torch::kUInt8: return MT_UINT8;
  case torch::kBFloat16: return MT_BFLOAT16;
  case torch::kFloat16: return MT_FLOAT16;
  default: throw std::invalid_argument("tensor has a dtype the shim does not expose");
  }
}

torch::Device device_of(int64_t code) {
  switch (code) {
  case MT_CPU: return torch::Device(torch::kCPU);
  case MT_CUDA: return torch::Device(torch::kCUDA);
  case MT_MPS: return torch::Device(torch::kMPS);
  }
  throw std::invalid_argument("unknown device code " + std::to_string(code));
}

int64_t device_code(const torch::Device &d) {
  if (d.is_cpu()) return MT_CPU;
  if (d.is_cuda()) return MT_CUDA;
  if (d.is_mps()) return MT_MPS;
  throw std::invalid_argument("tensor is on a device the shim does not expose");
}

torch::IntArrayRef shape_of(const int64_t *shape, int64_t ndim) {
  if (ndim < 0 || (ndim > 0 && shape == nullptr)) throw std::invalid_argument("bad shape");
  return torch::IntArrayRef(shape, static_cast<size_t>(ndim));
}

torch::TensorOptions options(int64_t dtype, int64_t device) {
  return torch::TensorOptions().dtype(dtype_of(dtype)).device(device_of(device));
}

void check_len(int64_t len, torch::IntArrayRef shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  if (len != n) {
    throw std::invalid_argument("data has " + std::to_string(len) + " elements but the shape holds " +
                                std::to_string(n));
  }
}

std::vector<torch::Tensor> list_of(const mt_tensor *ts, int64_t n) {
  if (n < 0 || (n > 0 && ts == nullptr)) throw std::invalid_argument("bad tensor list");
  std::vector<torch::Tensor> out;
  out.reserve(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; i++) out.push_back(get(ts[i]));
  return out;
}

template <typename T> int64_t copy_out(mt_tensor t, T *out, int64_t cap, torch::Dtype dtype) {
  return guard<int64_t>(0, [&]() -> int64_t {
    if (cap <= 0) return 0;
    if (out == nullptr) throw std::invalid_argument("null output buffer");
    // Device first, then dtype: MPS has no float64 to convert on.
    torch::Tensor flat = get(t).detach().to(torch::kCPU).to(dtype).contiguous().flatten();
    int64_t n = std::min<int64_t>(cap, flat.numel());
    std::memcpy(out, flat.data_ptr<T>(), static_cast<size_t>(n) * sizeof(T));
    return n;
  });
}

// Just enough JSON for a safetensors header: an object of
// name -> {"dtype": string, "shape": [int], "data_offsets": [int, int]}.
struct HeaderParser {
  const std::string &s;
  size_t i = 0;

  [[noreturn]] void fail(const char *what) {
    throw std::invalid_argument(std::string("bad safetensors header: ") + what + " at byte " + std::to_string(i));
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) i++;
  }
  char peek() {
    ws();
    if (i >= s.size()) fail("unexpected end");
    return s[i];
  }
  void expect(char c) {
    if (peek() != c) fail("unexpected character");
    i++;
  }
  bool accept(char c) {
    if (peek() != c) return false;
    i++;
    return true;
  }
  std::string string() {
    expect('"');
    std::string out;
    while (true) {
      if (i >= s.size()) fail("unterminated string");
      char c = s[i++];
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (i >= s.size()) fail("unterminated escape");
      char e = s[i++];
      switch (e) {
      case 'n': out.push_back('\n'); break;
      case 't': out.push_back('\t'); break;
      case 'r': out.push_back('\r'); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'u': fail("\\u escapes in names are not supported");
      default: out.push_back(e);
      }
    }
  }
  int64_t integer() {
    ws();
    size_t start = i;
    if (i < s.size() && s[i] == '-') i++;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
    if (start == i) fail("expected a number");
    return std::stoll(s.substr(start, i - start));
  }
  std::vector<int64_t> integers() {
    std::vector<int64_t> out;
    expect('[');
    if (accept(']')) return out;
    do out.push_back(integer());
    while (accept(','));
    expect(']');
    return out;
  }
  void skip_value() {
    char c = peek();
    if (c == '"') {
      string();
    } else if (c == '{') {
      i++;
      if (accept('}')) return;
      do {
        string();
        expect(':');
        skip_value();
      } while (accept(','));
      expect('}');
    } else if (c == '[') {
      i++;
      if (accept(']')) return;
      do skip_value();
      while (accept(','));
      expect(']');
    } else {
      while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') i++;
    }
  }
  weight_entry entry(std::string name) {
    weight_entry e;
    e.name = std::move(name);
    expect('{');
    do {
      std::string key = string();
      expect(':');
      if (key == "dtype") {
        e.dtype = string();
      } else if (key == "shape") {
        e.shape = integers();
      } else if (key == "data_offsets") {
        auto offsets = integers();
        if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0]) fail("bad data_offsets");
        e.begin = static_cast<uint64_t>(offsets[0]);
        e.end = static_cast<uint64_t>(offsets[1]);
      } else {
        skip_value();
      }
    } while (accept(','));
    expect('}');
    return e;
  }
};

torch::Dtype stored_dtype(const std::string &name) {
  static const std::unordered_map<std::string, torch::Dtype> known = {
      {"F16", torch::kFloat16}, {"BF16", torch::kBFloat16}, {"F32", torch::kFloat32}, {"F64", torch::kFloat64},
      {"I8", torch::kInt8},     {"I16", torch::kInt16},     {"I32", torch::kInt32},   {"I64", torch::kInt64},
      {"U8", torch::kUInt8},    {"BOOL", torch::kBool},
  };
  auto it = known.find(name);
  if (it == known.end()) throw std::invalid_argument("unsupported safetensors dtype " + name);
  return it->second;
}

// The safetensors name of a dtype the shim exposes.
const char *stored_name(torch::Dtype d) {
  switch (d) {
  case torch::kFloat32: return "F32";
  case torch::kFloat64: return "F64";
  case torch::kInt64: return "I64";
  case torch::kBool: return "BOOL";
  case torch::kUInt8: return "U8";
  case torch::kBFloat16: return "BF16";
  case torch::kFloat16: return "F16";
  default: throw std::invalid_argument("tensor has a dtype the shim does not expose");
  }
}

// A JSON string, for a name in a safetensors header.
std::string json_string(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\n': out += "\\n"; break;
    case '\t': out += "\\t"; break;
    case '\r': out += "\\r"; break;
    case '\b': out += "\\b"; break;
    case '\f': out += "\\f"; break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) throw std::invalid_argument("a weight's name has a control character");
      out.push_back(c);
    }
  }
  out.push_back('"');
  return out;
}

// What stb decoded, as a uint8 (C, H, W) tensor; frees stb's buffer.
torch::Tensor image_tensor(unsigned char *pixels, int width, int height, int channels, const std::string &what) {
  if (pixels == nullptr) {
    const char *why = stbi_failure_reason();
    throw std::invalid_argument("cannot read " + what + ": " + (why ? why : "unknown reason"));
  }
  torch::Tensor hwc = torch::from_blob(pixels, {height, width, channels}, torch::kUInt8);
  torch::Tensor chw = hwc.permute({2, 0, 1}).contiguous();
  stbi_image_free(pixels);
  return chw;
}

void check_channels(int64_t channels) {
  if (channels < 0 || channels > 4) throw std::invalid_argument("an image has 1 to 4 channels, or 0 for as many as it has");
}

// A uint8 (C, H, W) or (H, W) tensor as contiguous (H, W, C) bytes on the CPU.
torch::Tensor image_pixels(mt_tensor t) {
  torch::Tensor x = get(t).detach().to(torch::kCPU);
  if (x.scalar_type() != torch::kUInt8) throw std::invalid_argument("an image to write is a UInt8 tensor");
  if (x.dim() == 2) x = x.unsqueeze(0);
  if (x.dim() != 3 || x.size(0) < 1 || x.size(0) > 4) {
    throw std::invalid_argument("an image to write is (C, H, W) with 1 to 4 channels, or (H, W)");
  }
  return x.permute({1, 2, 0}).contiguous();
}

// Parameter `index` of an optimizer, counted across its groups.
torch::Tensor optim_param(mt_optim o, int64_t index) {
  if (o == nullptr) throw std::invalid_argument("null optimizer handle");
  int64_t i = index;
  for (auto &group : o->o->param_groups()) {
    auto &params = group.params();
    if (i >= 0 && i < static_cast<int64_t>(params.size())) return params[static_cast<size_t>(i)];
    i -= static_cast<int64_t>(params.size());
  }
  throw std::invalid_argument("the optimizer has no parameter " + std::to_string(index));
}

[[noreturn]] void no_field(const std::string &field) {
  throw std::invalid_argument("no optimizer state field " + field + " for this optimizer");
}

// Read the tensor `name` from `w` in the dtype it is stored as.
torch::Tensor read_stored(mt_weights w, const char *name) {
  if (w == nullptr || name == nullptr) throw std::invalid_argument("null weights handle or name");
  auto found = w->index.find(name);
  if (found == w->index.end()) throw std::invalid_argument(w->path + " has no tensor named " + name);
  const weight_entry &e = w->entries[found->second];
  torch::Tensor t = torch::empty(e.shape, stored_dtype(e.dtype));
  uint64_t bytes = e.end - e.begin;
  if (bytes != t.nbytes()) throw std::invalid_argument(std::string(name) + ": the data does not fit its shape");
  std::ifstream file(w->path, std::ios::binary);
  file.seekg(static_cast<std::streamoff>(w->data_start + e.begin));
  file.read(static_cast<char *>(t.data_ptr()), static_cast<std::streamsize>(bytes));
  if (!file) throw std::invalid_argument(w->path + " ends inside " + name);
  return t;
}

} // namespace

#define MT_BINARY(name, expr)                                                                      \
  mt_tensor name(mt_tensor a, mt_tensor b) {                                                       \
    return guard_tensor([&] {                                                                      \
      const torch::Tensor &x = get(a);                                                             \
      const torch::Tensor &y = get(b);                                                             \
      return expr;                                                                                 \
    });                                                                                            \
  }

#define MT_UNARY(name, expr)                                                                       \
  mt_tensor name(mt_tensor a) {                                                                    \
    return guard_tensor([&] {                                                                      \
      const torch::Tensor &x = get(a);                                                             \
      return expr;                                                                                 \
    });                                                                                            \
  }

extern "C" {

// --- errors ------------------------------------------------------------------

const char *mt_last_error(void) { return has_error ? last_error.c_str() : nullptr; }
int64_t mt_last_error_len(void) { return has_error ? static_cast<int64_t>(last_error.size()) : 0; }
void mt_clear_error(void) {
  has_error = false;
  last_error.clear();
}

// --- process-wide state ------------------------------------------------------

void mt_manual_seed(int64_t seed) {
  guard_void([&] { torch::manual_seed(static_cast<uint64_t>(seed)); });
}
int64_t mt_cuda_available(void) {
  return guard<int64_t>(0, [] { return torch::cuda::is_available() ? 1 : 0; });
}
int64_t mt_mps_available(void) {
  return guard<int64_t>(0, [] { return torch::mps::is_available() ? 1 : 0; });
}
int64_t mt_set_grad_enabled(int64_t enabled) {
  return guard<int64_t>(0, [&] {
    int64_t previous = torch::GradMode::is_enabled() ? 1 : 0;
    torch::GradMode::set_enabled(enabled != 0);
    return previous;
  });
}
int64_t mt_mps_allocated(void) {
  return guard<int64_t>(0, []() -> int64_t {
    if (!torch::mps::is_available()) return 0;
    return static_cast<int64_t>(at::detail::getMPSHooks().getCurrentAllocatedMemory());
  });
}
int64_t mt_live_tensors(void) { return live_tensors.load(); }
void mt_set_float32_matmul_precision(const char *precision) {
  guard_void([&] {
    std::string p = precision ? precision : "";
    if (p != "highest" && p != "high" && p != "medium") {
      throw std::invalid_argument("the float32 matmul precision is highest, high or medium, not " + p);
    }
    at::globalContext().setFloat32MatmulPrecision(p);
  });
}
void mt_autocast_enter(int64_t device, int64_t dtype) {
  guard_void([&] {
    at::DeviceType d = device_of(device).type();
    at::ScalarType want = dtype_of(dtype);
    if (!at::isFloatingType(want)) throw std::invalid_argument("autocast takes a floating dtype");
    autocasts.push_back({d, at::autocast::is_autocast_enabled(d), at::autocast::get_autocast_dtype(d)});
    at::autocast::set_autocast_dtype(d, want);
    at::autocast::set_autocast_enabled(d, true);
    at::autocast::increment_nesting();
  });
}
void mt_autocast_exit(void) {
  guard_void([&] {
    if (autocasts.empty()) throw std::invalid_argument("mt_autocast_exit without a matching mt_autocast_enter");
    autocast_saved saved = autocasts.back();
    autocasts.pop_back();
    at::autocast::set_autocast_enabled(saved.device, saved.enabled);
    at::autocast::set_autocast_dtype(saved.device, saved.dtype);
    // The casts autocast cached are kept until the outermost region ends.
    if (at::autocast::decrement_nesting() == 0) at::autocast::clear_cache();
  });
}

// --- creation ----------------------------------------------------------------

mt_tensor mt_zeros(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device) {
  return guard_tensor([&] { return torch::zeros(shape_of(shape, ndim), options(dtype, device)); });
}
mt_tensor mt_ones(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device) {
  return guard_tensor([&] { return torch::ones(shape_of(shape, ndim), options(dtype, device)); });
}
mt_tensor mt_full(const int64_t *shape, int64_t ndim, double value, int64_t dtype, int64_t device) {
  return guard_tensor([&] { return torch::full(shape_of(shape, ndim), value, options(dtype, device)); });
}
mt_tensor mt_randn(const int64_t *shape, int64_t ndim, int64_t device) {
  // Sampled on the CPU so a seed gives the same values on every device.
  return guard_tensor([&] { return torch::randn(shape_of(shape, ndim)).to(device_of(device)); });
}
mt_tensor mt_rand(const int64_t *shape, int64_t ndim, int64_t device) {
  return guard_tensor([&] { return torch::rand(shape_of(shape, ndim)).to(device_of(device)); });
}
mt_tensor mt_randn_on(const int64_t *shape, int64_t ndim, int64_t device) {
  return guard_tensor([&] { return torch::randn(shape_of(shape, ndim), options(MT_FLOAT32, device)); });
}
namespace {
torch::TensorOptions floating(int64_t dtype, int64_t device) {
  if (!at::isFloatingType(dtype_of(dtype))) throw std::invalid_argument("random samples take a floating dtype");
  return options(dtype, device);
}
} // namespace
mt_tensor mt_randn_with(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device) {
  return guard_tensor([&] { return torch::randn(shape_of(shape, ndim), floating(dtype, device)); });
}
mt_tensor mt_rand_with(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device) {
  return guard_tensor([&] { return torch::rand(shape_of(shape, ndim), floating(dtype, device)); });
}
mt_tensor mt_randperm(int64_t n, int64_t device) {
  return guard_tensor([&] { return torch::randperm(n, options(MT_INT64, device)); });
}
mt_tensor mt_arange(int64_t start, int64_t end, int64_t step, int64_t device) {
  return guard_tensor([&] { return torch::arange(start, end, step, options(MT_INT64, device)); });
}
mt_tensor mt_scalar_f64(double value, int64_t dtype, int64_t device) {
  return guard_tensor([&] { return torch::scalar_tensor(value, options(dtype, device)); });
}
mt_tensor mt_from_f64(const double *data, int64_t len, const int64_t *shape, int64_t ndim, int64_t dtype,
                      int64_t device) {
  return guard_tensor([&] {
    auto dims = shape_of(shape, ndim);
    check_len(len, dims);
    torch::Tensor t = torch::empty(dims, torch::kFloat64);
    if (len > 0) std::memcpy(t.data_ptr<double>(), data, static_cast<size_t>(len) * sizeof(double));
    // Dtype on the CPU, then device: MPS has no float64 to convert from.
    return t.to(dtype_of(dtype)).to(device_of(device));
  });
}
mt_tensor mt_from_i64(const int64_t *data, int64_t len, const int64_t *shape, int64_t ndim, int64_t device) {
  return guard_tensor([&] {
    auto dims = shape_of(shape, ndim);
    check_len(len, dims);
    torch::Tensor t = torch::empty(dims, torch::kInt64);
    if (len > 0) std::memcpy(t.data_ptr<int64_t>(), data, static_cast<size_t>(len) * sizeof(int64_t));
    return t.to(device_of(device));
  });
}

mt_tensor mt_from_bytes(const uint8_t *data, int64_t len, const int64_t *shape, int64_t ndim, int64_t dtype,
                        int64_t device) {
  return guard_tensor([&] {
    torch::Tensor t = torch::empty(shape_of(shape, ndim), dtype_of(dtype));
    if (len != static_cast<int64_t>(t.nbytes())) {
      throw std::invalid_argument("data has " + std::to_string(len) + " bytes but the shape and dtype hold " +
                                  std::to_string(t.nbytes()));
    }
    if (len > 0) {
      if (data == nullptr) throw std::invalid_argument("null data");
      std::memcpy(t.data_ptr(), data, static_cast<size_t>(len));
    }
    return t.to(device_of(device));
  });
}

void mt_free(mt_tensor t) {
  if (t == nullptr) return;
  if (t->scope >= 0) scopes[static_cast<size_t>(t->scope)].erase(t);
  live_tensors.fetch_sub(1);
  delete t;
}

// --- scopes ------------------------------------------------------------------

int64_t mt_scope_enter(void) {
  scopes.emplace_back();
  return static_cast<int64_t>(scopes.size());
}
void mt_scope_exit(void) {
  if (scopes.empty()) {
    set_error("mt_scope_exit without a matching mt_scope_enter");
    return;
  }
  for (mt_tensor h : scopes.back()) {
    live_tensors.fetch_sub(1);
    delete h;
  }
  scopes.pop_back();
}
int64_t mt_scope_size(void) { return scopes.empty() ? 0 : static_cast<int64_t>(scopes.back().size()); }
void mt_keep(mt_tensor t) {
  if (t == nullptr || t->scope < 0) return;
  scopes[static_cast<size_t>(t->scope)].erase(t);
  t->scope -= 1;
  if (t->scope >= 0) scopes[static_cast<size_t>(t->scope)].insert(t);
}

// --- inspection --------------------------------------------------------------

int64_t mt_ndim(mt_tensor t) {
  return guard<int64_t>(0, [&] { return get(t).dim(); });
}
int64_t mt_size(mt_tensor t, int64_t dim) {
  return guard<int64_t>(0, [&] { return get(t).size(dim); });
}
int64_t mt_numel(mt_tensor t) {
  return guard<int64_t>(0, [&] { return static_cast<int64_t>(get(t).numel()); });
}
int64_t mt_dtype(mt_tensor t) {
  return guard<int64_t>(0, [&] { return dtype_code(get(t).scalar_type()); });
}
int64_t mt_device(mt_tensor t) {
  return guard<int64_t>(0, [&] { return device_code(get(t).device()); });
}
int64_t mt_requires_grad(mt_tensor t) {
  return guard<int64_t>(0, [&] { return get(t).requires_grad() ? 1 : 0; });
}
double mt_item_f64(mt_tensor t) {
  return guard<double>(0.0, [&] { return get(t).item<double>(); });
}
int64_t mt_item_i64(mt_tensor t) {
  return guard<int64_t>(0, [&] { return get(t).item<int64_t>(); });
}
int64_t mt_copy_f64(mt_tensor t, double *out, int64_t cap) { return copy_out<double>(t, out, cap, torch::kFloat64); }
int64_t mt_copy_i64(mt_tensor t, int64_t *out, int64_t cap) { return copy_out<int64_t>(t, out, cap, torch::kInt64); }
int64_t mt_nbytes(mt_tensor t) {
  return guard<int64_t>(0, [&] { return static_cast<int64_t>(get(t).nbytes()); });
}
int64_t mt_copy_bytes(mt_tensor t, uint8_t *out, int64_t cap) {
  return guard<int64_t>(0, [&]() -> int64_t {
    if (cap <= 0) return 0;
    if (out == nullptr) throw std::invalid_argument("null output buffer");
    torch::Tensor flat = get(t).detach().to(torch::kCPU).contiguous();
    int64_t n = std::min<int64_t>(cap, static_cast<int64_t>(flat.nbytes()));
    std::memcpy(out, flat.data_ptr(), static_cast<size_t>(n));
    return n;
  });
}
int64_t mt_to_string(mt_tensor t, char *out, int64_t cap) {
  return guard<int64_t>(0, [&] {
    std::ostringstream s;
    s << get(t);
    std::string text = s.str();
    if (out != nullptr && cap > 0) {
      std::memcpy(out, text.data(), std::min<size_t>(static_cast<size_t>(cap), text.size()));
    }
    return static_cast<int64_t>(text.size());
  });
}

// --- conversion --------------------------------------------------------------

mt_tensor mt_to_device(mt_tensor t, int64_t device) {
  return guard_tensor([&] { return get(t).to(device_of(device)); });
}
mt_tensor mt_to_dtype(mt_tensor t, int64_t dtype) {
  return guard_tensor([&] { return get(t).to(dtype_of(dtype)); });
}
MT_UNARY(mt_clone, x.clone())
MT_UNARY(mt_detach, x.detach())

// --- shape -------------------------------------------------------------------

mt_tensor mt_reshape(mt_tensor t, const int64_t *shape, int64_t ndim) {
  return guard_tensor([&] { return get(t).reshape(shape_of(shape, ndim)); });
}
mt_tensor mt_transpose(mt_tensor t, int64_t dim0, int64_t dim1) {
  return guard_tensor([&] { return get(t).transpose(dim0, dim1); });
}
mt_tensor mt_squeeze(mt_tensor t, int64_t dim) {
  return guard_tensor([&] { return get(t).squeeze(dim); });
}
mt_tensor mt_unsqueeze(mt_tensor t, int64_t dim) {
  return guard_tensor([&] { return get(t).unsqueeze(dim); });
}
mt_tensor mt_cat(const mt_tensor *ts, int64_t n, int64_t dim) {
  return guard_tensor([&] { return torch::cat(list_of(ts, n), dim); });
}
mt_tensor mt_stack(const mt_tensor *ts, int64_t n, int64_t dim) {
  return guard_tensor([&] { return torch::stack(list_of(ts, n), dim); });
}
mt_tensor mt_index_select(mt_tensor t, int64_t dim, mt_tensor index) {
  return guard_tensor([&] { return get(t).index_select(dim, get(index)); });
}
mt_tensor mt_gather(mt_tensor t, int64_t dim, mt_tensor index) {
  return guard_tensor([&] { return get(t).gather(dim, get(index)); });
}
mt_tensor mt_narrow(mt_tensor t, int64_t dim, int64_t start, int64_t length) {
  return guard_tensor([&] { return get(t).narrow(dim, start, length); });
}

mt_tensor mt_index_put(mt_tensor t, mt_tensor index, mt_tensor values) {
  return guard_tensor([&] {
    c10::List<std::optional<torch::Tensor>> indices;
    indices.push_back(get(index));
    return get(t).index_put(indices, get(values));
  });
}
mt_tensor mt_masked_scatter(mt_tensor t, mt_tensor mask, mt_tensor source) {
  return guard_tensor([&] { return get(t).masked_scatter(get(mask), get(source)); });
}
mt_tensor mt_permute(mt_tensor t, const int64_t *dims, int64_t ndim) {
  return guard_tensor([&] { return get(t).permute(shape_of(dims, ndim)); });
}

// --- arithmetic --------------------------------------------------------------

MT_BINARY(mt_add, x + y)
MT_BINARY(mt_sub, x - y)
MT_BINARY(mt_mul, x * y)
MT_BINARY(mt_div, x / y)
MT_BINARY(mt_matmul, torch::matmul(x, y))
// Not every device has a solver (MPS has none), and the systems here are small.
MT_BINARY(mt_solve, torch::linalg_solve(x.to(torch::kCPU), y.to(torch::kCPU)).to(y.device()))
mt_tensor mt_add_scalar(mt_tensor a, double s) {
  return guard_tensor([&] { return get(a) + s; });
}
mt_tensor mt_mul_scalar(mt_tensor a, double s) {
  return guard_tensor([&] { return get(a) * s; });
}
mt_tensor mt_pow_scalar(mt_tensor a, double exponent) {
  return guard_tensor([&] { return get(a).pow(exponent); });
}
mt_tensor mt_clamp(mt_tensor a, double min, double max) {
  return guard_tensor([&] { return get(a).clamp(min, max); });
}

// --- unary -------------------------------------------------------------------

MT_UNARY(mt_neg, -x)
MT_UNARY(mt_exp, x.exp())
MT_UNARY(mt_log, x.log())
MT_UNARY(mt_sqrt, x.sqrt())
MT_UNARY(mt_abs, x.abs())
MT_UNARY(mt_tanh, x.tanh())
MT_UNARY(mt_sigmoid, x.sigmoid())
MT_UNARY(mt_relu, x.relu())
MT_UNARY(mt_gelu, torch::gelu(x))
MT_UNARY(mt_silu, torch::silu(x))
MT_UNARY(mt_gelu_tanh, torch::gelu(x, "tanh"))
MT_UNARY(mt_rsqrt, x.rsqrt())
MT_UNARY(mt_floor, x.floor())
MT_UNARY(mt_round, x.round())
MT_UNARY(mt_sin, x.sin())
MT_UNARY(mt_cos, x.cos())

// --- reductions --------------------------------------------------------------

MT_UNARY(mt_sum, x.sum())
MT_UNARY(mt_mean, x.mean())
mt_tensor mt_sum_dim(mt_tensor a, int64_t dim, int64_t keepdim) {
  return guard_tensor([&] { return get(a).sum(dim, keepdim != 0); });
}
mt_tensor mt_mean_dim(mt_tensor a, int64_t dim, int64_t keepdim) {
  return guard_tensor([&] { return get(a).mean(dim, keepdim != 0); });
}
mt_tensor mt_argmax(mt_tensor a, int64_t dim, int64_t keepdim) {
  return guard_tensor([&] { return get(a).argmax(dim, keepdim != 0); });
}
MT_UNARY(mt_amax, x.amax())
MT_UNARY(mt_amin, x.amin())
mt_tensor mt_amin_dim(mt_tensor a, int64_t dim, int64_t keepdim) {
  return guard_tensor([&] { return get(a).amin(dim, keepdim != 0); });
}
mt_tensor mt_amax_dim(mt_tensor a, int64_t dim, int64_t keepdim) {
  return guard_tensor([&] { return get(a).amax(dim, keepdim != 0); });
}
mt_tensor mt_topk_indices(mt_tensor a, int64_t k, int64_t dim) {
  return guard_tensor([&] { return std::get<1>(get(a).topk(k, dim)); });
}
mt_tensor mt_bincount(mt_tensor a, int64_t length) {
  return guard_tensor([&] { return torch::bincount(get(a).flatten(), {}, length); });
}
mt_tensor mt_softmax(mt_tensor a, int64_t dim) {
  return guard_tensor([&] { return torch::softmax(get(a), dim); });
}
mt_tensor mt_log_softmax(mt_tensor a, int64_t dim) {
  return guard_tensor([&] { return torch::log_softmax(get(a), dim); });
}

// --- comparison --------------------------------------------------------------

MT_BINARY(mt_eq, x == y)
MT_BINARY(mt_lt, x < y)
MT_BINARY(mt_le, x <= y)
MT_BINARY(mt_gt, x > y)
MT_BINARY(mt_ge, x >= y)
MT_BINARY(mt_maximum, torch::maximum(x, y))
mt_tensor mt_compare_scalar(mt_tensor a, double s, int64_t op) {
  return guard_tensor([&] {
    const torch::Tensor &x = get(a);
    switch (op) {
    case 0: return x < s;
    case 1: return x <= s;
    case 2: return x > s;
    case 3: return x >= s;
    }
    throw std::invalid_argument("unknown comparison " + std::to_string(op));
  });
}
mt_tensor mt_where(mt_tensor cond, mt_tensor a, mt_tensor b) {
  return guard_tensor([&] { return torch::where(get(cond), get(a), get(b)); });
}
MT_UNARY(mt_isfinite, torch::isfinite(x))
MT_UNARY(mt_isnan, torch::isnan(x))
mt_tensor mt_nan_to_num(mt_tensor a, double nan, double posinf, double neginf) {
  return guard_tensor([&] { return torch::nan_to_num(get(a), nan, posinf, neginf); });
}
int64_t mt_allclose(mt_tensor a, mt_tensor b, double rtol, double atol) {
  return guard<int64_t>(0, [&] { return torch::allclose(get(a), get(b), rtol, atol) ? 1 : 0; });
}

// --- nn functional -----------------------------------------------------------

mt_tensor mt_linear(mt_tensor input, mt_tensor weight, mt_tensor bias) {
  return guard_tensor([&] {
    return torch::nn::functional::linear(get(input), get(weight), bias ? bias->t : torch::Tensor());
  });
}
mt_tensor mt_embedding(mt_tensor weight, mt_tensor indices) {
  return guard_tensor([&] { return torch::embedding(get(weight), get(indices)); });
}
mt_tensor mt_layer_norm(mt_tensor input, mt_tensor weight, mt_tensor bias, double eps) {
  return guard_tensor([&] {
    const torch::Tensor &w = get(weight);
    return torch::layer_norm(get(input), w.sizes(), w, get(bias), eps);
  });
}
mt_tensor mt_layer_norm_shape(mt_tensor input, const int64_t *shape, int64_t ndim, mt_tensor weight, mt_tensor bias,
                              double eps) {
  return guard_tensor([&] {
    std::optional<torch::Tensor> w, b;
    if (weight) w = weight->t;
    if (bias) b = bias->t;
    return torch::layer_norm(get(input), shape_of(shape, ndim), w, b, eps);
  });
}
mt_tensor mt_pad(mt_tensor input, int64_t left, int64_t right, int64_t top, int64_t bottom, int64_t mode) {
  return guard_tensor([&] {
    namespace F = torch::nn::functional;
    auto opts = F::PadFuncOptions({left, right, top, bottom});
    switch (mode) {
    case 0: break;
    case 1: opts.mode(torch::kReplicate); break;
    case 2: opts.mode(torch::kReflect); break;
    default: throw std::invalid_argument("unknown padding mode " + std::to_string(mode));
    }
    return F::pad(get(input), opts);
  });
}
mt_tensor mt_max_pool2d(mt_tensor input, int64_t kernel, int64_t stride, int64_t padding) {
  return guard_tensor([&] {
    return torch::max_pool2d(get(input), {kernel, kernel}, {stride, stride}, {padding, padding});
  });
}
mt_tensor mt_rms_norm(mt_tensor input, mt_tensor weight, double eps) {
  return guard_tensor([&] {
    const torch::Tensor &w = get(weight);
    return torch::rms_norm(get(input), w.sizes(), w, eps);
  });
}
mt_tensor mt_group_norm(mt_tensor input, int64_t groups, mt_tensor weight, mt_tensor bias, double eps) {
  return guard_tensor([&] { return torch::group_norm(get(input), groups, get(weight), get(bias), eps); });
}
mt_tensor mt_conv2d(mt_tensor input, mt_tensor weight, mt_tensor bias, int64_t stride, int64_t padding,
                    int64_t groups) {
  return guard_tensor([&] {
    return torch::conv2d(get(input), get(weight), bias ? bias->t : torch::Tensor(), {stride, stride},
                         {padding, padding}, {1, 1}, groups);
  });
}
mt_tensor mt_conv_transpose2d(mt_tensor input, mt_tensor weight, mt_tensor bias, int64_t stride, int64_t padding,
                              int64_t output_padding, int64_t groups) {
  return guard_tensor([&] {
    return torch::conv_transpose2d(get(input), get(weight), bias ? bias->t : torch::Tensor(), {stride, stride},
                                   {padding, padding}, {output_padding, output_padding}, groups);
  });
}
mt_tensor mt_avg_pool2d(mt_tensor input, int64_t kernel, int64_t stride) {
  return guard_tensor([&] { return torch::avg_pool2d(get(input), {kernel, kernel}, {stride, stride}); });
}
mt_tensor mt_interpolate(mt_tensor input, int64_t height, int64_t width, int64_t bilinear) {
  return guard_tensor([&] {
    if (bilinear != 0) return torch::upsample_bilinear2d(get(input), {height, width}, false);
    return torch::upsample_nearest2d(get(input), {height, width});
  });
}
mt_tensor mt_resize(mt_tensor input, int64_t height, int64_t width, int64_t mode, int64_t antialias) {
  return guard_tensor([&] {
    namespace F = torch::nn::functional;
    auto opts = F::InterpolateFuncOptions().size(std::vector<int64_t>{height, width});
    switch (mode) {
    case 0: opts.mode(torch::kNearest); break;
    case 1: opts.mode(torch::kBilinear).align_corners(false); break;
    case 2: opts.mode(torch::kBicubic).align_corners(false); break;
    default: throw std::invalid_argument("unknown resize mode " + std::to_string(mode));
    }
    if (antialias != 0) {
      if (mode == 0) throw std::invalid_argument("nearest-neighbour resizing has no antialiasing");
      opts.antialias(true);
    }
    return F::interpolate(get(input), opts);
  });
}
mt_tensor mt_dropout(mt_tensor input, double p, int64_t training) {
  return guard_tensor([&] { return torch::dropout(get(input), p, training != 0); });
}
mt_tensor mt_cross_entropy(mt_tensor logits, mt_tensor target) {
  return guard_tensor([&] { return torch::nn::functional::cross_entropy(get(logits), get(target)); });
}
mt_tensor mt_cross_entropy_ignoring(mt_tensor logits, mt_tensor target, int64_t ignore) {
  return guard_tensor([&] {
    return torch::nn::functional::cross_entropy(
        get(logits), get(target), torch::nn::functional::CrossEntropyFuncOptions().ignore_index(ignore));
  });
}
mt_tensor mt_mse_loss(mt_tensor input, mt_tensor target) {
  return guard_tensor([&] { return torch::mse_loss(get(input), get(target)); });
}

mt_tensor mt_attention(mt_tensor query, mt_tensor key, mt_tensor value, int64_t causal) {
  return guard_tensor([&] {
    return torch::scaled_dot_product_attention(get(query), get(key), get(value), {}, 0.0, causal != 0);
  });
}

mt_tensor mt_attention_masked(mt_tensor query, mt_tensor key, mt_tensor value, mt_tensor mask, int64_t causal) {
  return guard_tensor([&] {
    return torch::scaled_dot_product_attention(get(query), get(key), get(value), get(mask), 0.0, causal != 0);
  });
}

// --- autograd ----------------------------------------------------------------

void mt_set_requires_grad(mt_tensor t, int64_t requires_grad) {
  guard_void([&] {
    torch::Tensor x = get(t);
    x.set_requires_grad(requires_grad != 0);
  });
}
void mt_backward(mt_tensor loss) {
  guard_void([&] { get(loss).backward(); });
}
void mt_backward_with(mt_tensor t, mt_tensor grad) {
  guard_void([&] { get(t).backward(get(grad)); });
}
mt_tensor mt_grad(mt_tensor t) {
  return guard<mt_tensor>(nullptr, [&]() -> mt_tensor {
    torch::Tensor g = get(t).grad();
    return g.defined() ? wrap(g) : nullptr;
  });
}
void mt_zero_grad(mt_tensor t) {
  guard_void([&] {
    torch::Tensor g = get(t).grad();
    if (g.defined()) g.zero_();
  });
}
void mt_mul_inplace(mt_tensor t, mt_tensor other) {
  guard_void([&] {
    torch::NoGradGuard no_grad;
    torch::Tensor x = get(t);
    x.mul_(get(other));
  });
}
void mt_add_inplace(mt_tensor t, mt_tensor other, double alpha) {
  guard_void([&] {
    torch::NoGradGuard no_grad;
    torch::Tensor x = get(t);
    x.add_(get(other), alpha);
  });
}
void mt_lerp_inplace(mt_tensor t, mt_tensor end, double weight) {
  guard_void([&] {
    torch::NoGradGuard no_grad;
    torch::Tensor x = get(t);
    x.lerp_(get(end), weight);
  });
}
double mt_clip_grad_norm(const mt_tensor *params, int64_t n, double max_norm) {
  return guard<double>(0.0, [&] { return torch::nn::utils::clip_grad_norm_(list_of(params, n), max_norm); });
}

// --- optimizers --------------------------------------------------------------

mt_optim mt_sgd(const mt_tensor *params, int64_t n, double lr, double momentum, double weight_decay) {
  return guard<mt_optim>(nullptr, [&] {
    auto opts = torch::optim::SGDOptions(lr).momentum(momentum).weight_decay(weight_decay);
    return new mt_optim_s{std::make_unique<torch::optim::SGD>(list_of(params, n), opts)};
  });
}
mt_optim mt_adamw(const mt_tensor *params, int64_t n, double lr, double beta1, double beta2, double eps,
                  double weight_decay) {
  return guard<mt_optim>(nullptr, [&] {
    auto opts = torch::optim::AdamWOptions(lr).betas({beta1, beta2}).eps(eps).weight_decay(weight_decay);
    return new mt_optim_s{std::make_unique<torch::optim::AdamW>(list_of(params, n), opts)};
  });
}
void mt_optim_step(mt_optim o) {
  guard_void([&] {
    if (o == nullptr) throw std::invalid_argument("null optimizer handle");
    o->o->step();
  });
}
void mt_optim_zero_grad(mt_optim o) {
  guard_void([&] {
    if (o == nullptr) throw std::invalid_argument("null optimizer handle");
    o->o->zero_grad();
  });
}
void mt_optim_set_lr(mt_optim o, double lr) {
  guard_void([&] {
    if (o == nullptr) throw std::invalid_argument("null optimizer handle");
    for (auto &group : o->o->param_groups()) group.options().set_lr(lr);
  });
}
int64_t mt_optim_param_count(mt_optim o) {
  return guard<int64_t>(0, [&] {
    if (o == nullptr) throw std::invalid_argument("null optimizer handle");
    int64_t n = 0;
    for (auto &group : o->o->param_groups()) n += static_cast<int64_t>(group.params().size());
    return n;
  });
}
mt_tensor mt_optim_state_get(mt_optim o, int64_t index, const char *field) {
  return guard<mt_tensor>(nullptr, [&]() -> mt_tensor {
    if (field == nullptr) throw std::invalid_argument("null field");
    std::string f = field;
    if (f != "step" && f != "exp_avg" && f != "exp_avg_sq" && f != "max_exp_avg_sq" && f != "momentum_buffer") {
      throw std::invalid_argument("no optimizer state field " + f);
    }
    torch::Tensor p = optim_param(o, index);
    auto &state = o->o->state();
    auto found = state.find(p.unsafeGetTensorImpl());
    if (found == state.end()) return nullptr;
    // A field this kind of optimizer does not keep is answered as none.
    torch::Tensor out;
    if (auto *adam = dynamic_cast<torch::optim::AdamWParamState *>(found->second.get())) {
      if (f == "step") out = torch::scalar_tensor(adam->step(), torch::kInt64);
      else if (f == "exp_avg") out = adam->exp_avg();
      else if (f == "exp_avg_sq") out = adam->exp_avg_sq();
      else if (f == "max_exp_avg_sq") out = adam->max_exp_avg_sq();
    } else if (auto *sgd = dynamic_cast<torch::optim::SGDParamState *>(found->second.get())) {
      if (f == "momentum_buffer") out = sgd->momentum_buffer();
    } else {
      throw std::invalid_argument("the shim does not know this optimizer's state");
    }
    return out.defined() ? wrap(out.detach().clone()) : nullptr;
  });
}
void mt_optim_state_set(mt_optim o, int64_t index, const char *field, mt_tensor value) {
  guard_void([&] {
    if (field == nullptr) throw std::invalid_argument("null field");
    std::string f = field;
    torch::Tensor p = optim_param(o, index);
    torch::Tensor v = get(value).detach();
    auto like_param = [&] { return v.to(p.device(), p.scalar_type()).clone(); };
    auto &state = o->o->state();
    void *key = p.unsafeGetTensorImpl();
    bool adam = dynamic_cast<torch::optim::AdamW *>(o->o.get()) != nullptr;
    bool sgd = dynamic_cast<torch::optim::SGD *>(o->o.get()) != nullptr;
    if (state.find(key) == state.end()) {
      if (adam) {
        auto s = std::make_unique<torch::optim::AdamWParamState>();
        s->exp_avg(torch::zeros_like(p, torch::MemoryFormat::Preserve));
        s->exp_avg_sq(torch::zeros_like(p, torch::MemoryFormat::Preserve));
        state[key] = std::move(s);
      } else if (sgd) {
        state[key] = std::make_unique<torch::optim::SGDParamState>();
      } else {
        throw std::invalid_argument("the shim does not know this optimizer's state");
      }
    }
    if (adam) {
      auto &s = static_cast<torch::optim::AdamWParamState &>(*state[key]);
      if (f == "step") s.step(v.item<int64_t>());
      else if (f == "exp_avg") s.exp_avg(like_param());
      else if (f == "exp_avg_sq") s.exp_avg_sq(like_param());
      else if (f == "max_exp_avg_sq") s.max_exp_avg_sq(like_param());
      else no_field(f);
    } else {
      auto &s = static_cast<torch::optim::SGDParamState &>(*state[key]);
      if (f == "momentum_buffer") s.momentum_buffer(like_param());
      else no_field(f);
    }
  });
}
void mt_optim_free(mt_optim o) { delete o; }

// --- images ------------------------------------------------------------------

mt_tensor mt_read_image(const char *path, int64_t channels) {
  return guard_tensor([&] {
    if (path == nullptr) throw std::invalid_argument("null path");
    check_channels(channels);
    int width = 0, height = 0, stored = 0;
    unsigned char *pixels = stbi_load(path, &width, &height, &stored, static_cast<int>(channels));
    return image_tensor(pixels, width, height, channels ? static_cast<int>(channels) : stored, path);
  });
}
mt_tensor mt_decode_image(const uint8_t *data, int64_t len, int64_t channels) {
  return guard_tensor([&] {
    if (data == nullptr || len <= 0 || len > INT32_MAX) throw std::invalid_argument("no image data");
    check_channels(channels);
    int width = 0, height = 0, stored = 0;
    unsigned char *pixels =
        stbi_load_from_memory(data, static_cast<int>(len), &width, &height, &stored, static_cast<int>(channels));
    return image_tensor(pixels, width, height, channels ? static_cast<int>(channels) : stored, "the image data");
  });
}
void mt_write_png(const char *path, mt_tensor t) {
  guard_void([&] {
    if (path == nullptr) throw std::invalid_argument("null path");
    torch::Tensor hwc = image_pixels(t);
    int h = static_cast<int>(hwc.size(0)), w = static_cast<int>(hwc.size(1)), c = static_cast<int>(hwc.size(2));
    if (stbi_write_png(path, w, h, c, hwc.data_ptr(), w * c) == 0) {
      throw std::invalid_argument(std::string("cannot write ") + path);
    }
  });
}
void mt_write_jpeg(const char *path, mt_tensor t, int64_t quality) {
  guard_void([&] {
    if (path == nullptr) throw std::invalid_argument("null path");
    if (quality < 1 || quality > 100) throw std::invalid_argument("a JPEG's quality is 1 to 100");
    torch::Tensor hwc = image_pixels(t);
    int h = static_cast<int>(hwc.size(0)), w = static_cast<int>(hwc.size(1)), c = static_cast<int>(hwc.size(2));
    if (c == 2 || c == 4) throw std::invalid_argument("a JPEG has no alpha: write 1 or 3 channels");
    if (stbi_write_jpg(path, w, h, c, hwc.data_ptr(), static_cast<int>(quality)) == 0) {
      throw std::invalid_argument(std::string("cannot write ") + path);
    }
  });
}

// --- weight files ------------------------------------------------------------

mt_weights mt_weights_open(const char *path) {
  return guard<mt_weights>(nullptr, [&] {
    if (path == nullptr) throw std::invalid_argument("null path");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument(std::string("cannot open ") + path);
    unsigned char raw[8];
    file.read(reinterpret_cast<char *>(raw), 8);
    if (!file) throw std::invalid_argument(std::string(path) + " is too short to be a safetensors file");
    uint64_t header_len = 0;
    for (int b = 7; b >= 0; b--) header_len = (header_len << 8) | raw[b];
    if (header_len > (uint64_t{1} << 30)) throw std::invalid_argument(std::string(path) + " is not a safetensors file");
    std::string header(static_cast<size_t>(header_len), '\0');
    file.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!file) throw std::invalid_argument(std::string(path) + " ends inside its header");

    auto w = std::make_unique<mt_weights_s>();
    w->path = path;
    w->data_start = 8 + header_len;
    HeaderParser p{header};
    p.expect('{');
    if (!p.accept('}')) {
      do {
        std::string name = p.string();
        p.expect(':');
        if (name == "__metadata__") {
          p.skip_value();
        } else {
          w->index[name] = w->entries.size();
          w->entries.push_back(p.entry(name));
        }
      } while (p.accept(','));
      p.expect('}');
    }
    return w.release();
  });
}
int64_t mt_weights_count(mt_weights w) { return w ? static_cast<int64_t>(w->entries.size()) : 0; }
const char *mt_weights_name(mt_weights w, int64_t i) {
  if (w == nullptr || i < 0 || i >= static_cast<int64_t>(w->entries.size())) return nullptr;
  return w->entries[static_cast<size_t>(i)].name.c_str();
}
mt_tensor mt_weights_get(mt_weights w, const char *name) {
  return guard_tensor([&] {
    torch::Tensor t = read_stored(w, name);
    if (t.is_floating_point()) return t.scalar_type() == torch::kFloat64 ? t : t.to(torch::kFloat32);
    auto kind = t.scalar_type();
    return kind == torch::kBool || kind == torch::kUInt8 ? t : t.to(torch::kInt64);
  });
}
mt_tensor mt_weights_get_stored(mt_weights w, const char *name) {
  return guard_tensor([&] {
    torch::Tensor t = read_stored(w, name);
    auto kind = t.scalar_type();
    return kind == torch::kInt8 || kind == torch::kInt16 || kind == torch::kInt32 ? t.to(torch::kInt64) : t;
  });
}
void mt_weights_free(mt_weights w) { delete w; }

mt_weights_writer mt_weights_writer_new(void) {
  return guard<mt_weights_writer>(nullptr, [] { return new mt_weights_writer_s{}; });
}
void mt_weights_writer_add(mt_weights_writer w, const char *name, mt_tensor t) {
  guard_void([&] {
    if (w == nullptr || name == nullptr) throw std::invalid_argument("null weights writer or name");
    if (std::string(name) == "__metadata__") throw std::invalid_argument("__metadata__ is not a tensor's name");
    for (const auto &[have, _] : w->tensors) {
      if (have == name) throw std::invalid_argument(std::string("two tensors are named ") + name);
    }
    torch::Tensor x = get(t).detach().to(torch::kCPU).contiguous();
    stored_name(x.scalar_type());
    w->tensors.emplace_back(name, std::move(x));
  });
}
void mt_weights_writer_save(mt_weights_writer w, const char *path) {
  guard_void([&] {
    if (w == nullptr || path == nullptr) throw std::invalid_argument("null weights writer or path");
    std::string header = "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < w->tensors.size(); i++) {
      const auto &[name, t] = w->tensors[i];
      if (i > 0) header += ",";
      header += json_string(name) + ":{\"dtype\":\"" + stored_name(t.scalar_type()) + "\",\"shape\":[";
      for (int64_t d = 0; d < t.dim(); d++) header += (d > 0 ? "," : "") + std::to_string(t.size(d));
      uint64_t end = offset + t.nbytes();
      header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
      offset = end;
    }
    header += "}";
    // Padded with spaces so the data starts 8-byte aligned, as safetensors does.
    while ((8 + header.size()) % 8 != 0) header.push_back(' ');
    // Written beside it and renamed over it, so a run stopped halfway through
    // leaves the last checkpoint whole.
    std::string partial = std::string(path) + ".partial";
    std::ofstream file(partial, std::ios::binary | std::ios::trunc);
    if (!file) throw std::invalid_argument(std::string("cannot write ") + partial);
    unsigned char raw[8];
    uint64_t len = header.size();
    for (int b = 0; b < 8; b++) raw[b] = static_cast<unsigned char>(len >> (8 * b));
    file.write(reinterpret_cast<const char *>(raw), 8);
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto &[name, t] : w->tensors) {
      file.write(static_cast<const char *>(t.data_ptr()), static_cast<std::streamsize>(t.nbytes()));
    }
    file.close();
    if (!file) {
      std::remove(partial.c_str());
      throw std::invalid_argument(std::string("could not finish writing ") + partial);
    }
    if (std::rename(partial.c_str(), path) != 0) {
      std::remove(partial.c_str());
      throw std::invalid_argument(std::string("could not rename ") + partial + " to " + path);
    }
  });
}
void mt_weights_writer_free(mt_weights_writer w) { delete w; }

} // extern "C"
