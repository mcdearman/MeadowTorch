/* C ABI over libtorch for the Meadow `Torch` package.
 *
 * Only int64_t, double, pointers and NUL-terminated strings cross the boundary.
 * A tensor handle owns a reference to its tensor and must be released with
 * mt_free, or by the scope it was made in (see mt_scope_enter). A function that fails returns NULL (handles), 0 (numbers) or does
 * nothing (void), and records a message readable with mt_last_error.
 */
#ifndef MEADOW_TORCH_H
#define MEADOW_TORCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mt_tensor_s *mt_tensor;
typedef struct mt_optim_s *mt_optim;
typedef struct mt_weights_s *mt_weights;
typedef struct mt_weights_writer_s *mt_weights_writer;

/* dtype codes */
enum { MT_FLOAT32 = 0, MT_FLOAT64 = 1, MT_INT64 = 2, MT_BOOL = 3, MT_UINT8 = 4, MT_BFLOAT16 = 5, MT_FLOAT16 = 6 };
/* device codes */
enum { MT_CPU = 0, MT_CUDA = 1, MT_MPS = 2 };

/* --- errors ----------------------------------------------------------------- */
/* The message of the last failed call on this thread, or NULL if none. */
const char *mt_last_error(void);
/* Its length in bytes, 0 if none. */
int64_t mt_last_error_len(void);
void mt_clear_error(void);

/* --- process-wide state ----------------------------------------------------- */
void mt_manual_seed(int64_t seed);
int64_t mt_cuda_available(void);
int64_t mt_mps_available(void);
/* Returns the previous setting. */
int64_t mt_set_grad_enabled(int64_t enabled);
/* Bytes the MPS device holds for tensors right now; 0 where there is no MPS. */
int64_t mt_mps_allocated(void);
/* Tensor handles alive right now; for leak checks in tests. */
int64_t mt_live_tensors(void);
/* How float32 matrix products may run on CUDA: "highest" (strict float32,
 * libtorch's default), "high" (TensorFloat-32, much faster on Ampere and
 * later) or "medium" (bfloat16 inside). Process-wide. */
void mt_set_float32_matmul_precision(const char *precision);
/* Autocast on `device` to the floating `dtype` until the matching
 * mt_autocast_exit, which puts back what was set before. Per thread, and nests. */
void mt_autocast_enter(int64_t device, int64_t dtype);
void mt_autocast_exit(void);

/* --- creation --------------------------------------------------------------- */
mt_tensor mt_zeros(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device);
mt_tensor mt_ones(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device);
mt_tensor mt_full(const int64_t *shape, int64_t ndim, double value, int64_t dtype, int64_t device);
mt_tensor mt_randn(const int64_t *shape, int64_t ndim, int64_t device);
mt_tensor mt_rand(const int64_t *shape, int64_t ndim, int64_t device);
/* Standard normal and uniform [0, 1) samples drawn in the floating `dtype` on
 * `device` by its own generator, not drawn as float32 and cast. */
mt_tensor mt_randn_with(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device);
mt_tensor mt_rand_with(const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device);
/* A random permutation of 0 .. n-1, int64. */
mt_tensor mt_randperm(int64_t n, int64_t device);
/* Sampled on `device` itself, by its own generator: faster than mt_randn for a
 * GPU, but a seed gives different values on different devices. */
mt_tensor mt_randn_on(const int64_t *shape, int64_t ndim, int64_t device);
mt_tensor mt_arange(int64_t start, int64_t end, int64_t step, int64_t device);
mt_tensor mt_scalar_f64(double value, int64_t dtype, int64_t device);
/* Copies `len` values; `len` must equal the product of `shape`. */
mt_tensor mt_from_f64(const double *data, int64_t len, const int64_t *shape, int64_t ndim, int64_t dtype, int64_t device);
mt_tensor mt_from_i64(const int64_t *data, int64_t len, const int64_t *shape, int64_t ndim, int64_t device);
/* A tensor of `shape` and `dtype` whose little-endian bytes are the `len` at
 * `data`; `len` must be the size of that tensor in bytes. */
mt_tensor mt_from_bytes(const uint8_t *data, int64_t len, const int64_t *shape, int64_t ndim, int64_t dtype,
                        int64_t device);

void mt_free(mt_tensor t);

/* --- scopes ----------------------------------------------------------------- */
/* A handle made while a scope is open belongs to the innermost one, and
 * mt_scope_exit frees every handle the scope still owns. mt_keep hands a handle
 * to the enclosing scope, or to nobody if there is none, so it outlives the
 * exit. Scopes are per thread. mt_scope_enter returns the new depth. */
int64_t mt_scope_enter(void);
void mt_scope_exit(void);
/* Handles the innermost scope owns; 0 outside every scope. */
int64_t mt_scope_size(void);
void mt_keep(mt_tensor t);

/* --- inspection ------------------------------------------------------------- */
int64_t mt_ndim(mt_tensor t);
int64_t mt_size(mt_tensor t, int64_t dim);
int64_t mt_numel(mt_tensor t);
int64_t mt_dtype(mt_tensor t);
int64_t mt_device(mt_tensor t);
int64_t mt_requires_grad(mt_tensor t);
double mt_item_f64(mt_tensor t);
int64_t mt_item_i64(mt_tensor t);
/* Copy up to `cap` elements in row-major order; returns how many were written. */
int64_t mt_copy_f64(mt_tensor t, double *out, int64_t cap);
int64_t mt_copy_i64(mt_tensor t, int64_t *out, int64_t cap);
/* The size of the tensor's data in bytes, in its own dtype. */
int64_t mt_nbytes(mt_tensor t);
/* Copy up to `cap` bytes of the tensor's data, in its own dtype, row-major and
 * on the CPU; returns how many were written. */
int64_t mt_copy_bytes(mt_tensor t, uint8_t *out, int64_t cap);
/* Write the printed form into `out` (not NUL-terminated beyond `cap`); returns
 * the full length, so a caller can size a buffer by calling with cap = 0. */
int64_t mt_to_string(mt_tensor t, char *out, int64_t cap);

/* --- conversion ------------------------------------------------------------- */
mt_tensor mt_to_device(mt_tensor t, int64_t device);
mt_tensor mt_to_dtype(mt_tensor t, int64_t dtype);
mt_tensor mt_clone(mt_tensor t);
mt_tensor mt_detach(mt_tensor t);

/* --- shape ------------------------------------------------------------------ */
mt_tensor mt_reshape(mt_tensor t, const int64_t *shape, int64_t ndim);
mt_tensor mt_transpose(mt_tensor t, int64_t dim0, int64_t dim1);
mt_tensor mt_squeeze(mt_tensor t, int64_t dim);
mt_tensor mt_unsqueeze(mt_tensor t, int64_t dim);
mt_tensor mt_cat(const mt_tensor *ts, int64_t n, int64_t dim);
mt_tensor mt_stack(const mt_tensor *ts, int64_t n, int64_t dim);
mt_tensor mt_index_select(mt_tensor t, int64_t dim, mt_tensor index);
/* The elements of `t` along `dim` that the int64 tensor `index`, of the same
 * rank, names. */
mt_tensor mt_gather(mt_tensor t, int64_t dim, mt_tensor index);
mt_tensor mt_narrow(mt_tensor t, int64_t dim, int64_t start, int64_t length);
/* A copy of `t` with the rows (along dimension 0) that the int64 tensor
 * `index` names replaced by those of `values`; differentiable. */
mt_tensor mt_index_put(mt_tensor t, mt_tensor index, mt_tensor values);
/* A copy of `t` with the elements where the bool tensor `mask` holds replaced,
 * in row-major order, by the first elements of `source`. */
mt_tensor mt_masked_scatter(mt_tensor t, mt_tensor mask, mt_tensor source);
/* The dimensions of `t` in the order `dims` names them. */
mt_tensor mt_permute(mt_tensor t, const int64_t *dims, int64_t ndim);

/* --- arithmetic (broadcasting) ---------------------------------------------- */
mt_tensor mt_add(mt_tensor a, mt_tensor b);
mt_tensor mt_sub(mt_tensor a, mt_tensor b);
mt_tensor mt_mul(mt_tensor a, mt_tensor b);
mt_tensor mt_div(mt_tensor a, mt_tensor b);
mt_tensor mt_matmul(mt_tensor a, mt_tensor b);
/* X such that a X = b, for a square `a`. Solved on the CPU, whatever device
 * the arguments are on, and answered on `b`'s device. */
mt_tensor mt_solve(mt_tensor a, mt_tensor b);
mt_tensor mt_add_scalar(mt_tensor a, double s);
mt_tensor mt_mul_scalar(mt_tensor a, double s);
mt_tensor mt_pow_scalar(mt_tensor a, double exponent);
mt_tensor mt_clamp(mt_tensor a, double min, double max);

/* --- unary ------------------------------------------------------------------ */
mt_tensor mt_neg(mt_tensor a);
mt_tensor mt_exp(mt_tensor a);
mt_tensor mt_log(mt_tensor a);
mt_tensor mt_sqrt(mt_tensor a);
mt_tensor mt_abs(mt_tensor a);
mt_tensor mt_tanh(mt_tensor a);
mt_tensor mt_sigmoid(mt_tensor a);
mt_tensor mt_relu(mt_tensor a);
mt_tensor mt_gelu(mt_tensor a);
mt_tensor mt_silu(mt_tensor a);
/* GELU with PyTorch's tanh approximation (approximate="tanh"). */
mt_tensor mt_gelu_tanh(mt_tensor a);
mt_tensor mt_rsqrt(mt_tensor a);
mt_tensor mt_floor(mt_tensor a);
/* To the nearest integer, halves to the even one, as torch.round. */
mt_tensor mt_round(mt_tensor a);
mt_tensor mt_sin(mt_tensor a);
mt_tensor mt_cos(mt_tensor a);

/* --- reductions ------------------------------------------------------------- */
mt_tensor mt_sum(mt_tensor a);
mt_tensor mt_mean(mt_tensor a);
mt_tensor mt_sum_dim(mt_tensor a, int64_t dim, int64_t keepdim);
mt_tensor mt_mean_dim(mt_tensor a, int64_t dim, int64_t keepdim);
mt_tensor mt_argmax(mt_tensor a, int64_t dim, int64_t keepdim);
/* The largest element: of the whole tensor, or along `dim`. */
mt_tensor mt_amax(mt_tensor a);
mt_tensor mt_amax_dim(mt_tensor a, int64_t dim, int64_t keepdim);
/* The smallest element: of the whole tensor, or along `dim`. */
mt_tensor mt_amin(mt_tensor a);
mt_tensor mt_amin_dim(mt_tensor a, int64_t dim, int64_t keepdim);
/* The positions of the `k` largest elements along `dim`, largest first. */
mt_tensor mt_topk_indices(mt_tensor a, int64_t k, int64_t dim);
/* How often each value 0 .. length-1 occurs in an int64 tensor of any shape. */
mt_tensor mt_bincount(mt_tensor a, int64_t length);
mt_tensor mt_softmax(mt_tensor a, int64_t dim);
mt_tensor mt_log_softmax(mt_tensor a, int64_t dim);

/* --- comparison ------------------------------------------------------------- */
mt_tensor mt_eq(mt_tensor a, mt_tensor b);
/* Elementwise a < b, a <= b, a > b, a >= b, as bool tensors. */
mt_tensor mt_lt(mt_tensor a, mt_tensor b);
mt_tensor mt_le(mt_tensor a, mt_tensor b);
mt_tensor mt_gt(mt_tensor a, mt_tensor b);
mt_tensor mt_ge(mt_tensor a, mt_tensor b);
/* The larger of a and b, elementwise, broadcasting. */
mt_tensor mt_maximum(mt_tensor a, mt_tensor b);
/* a against the scalar s: `op` 0 is <, 1 <=, 2 >, 3 >=. */
mt_tensor mt_compare_scalar(mt_tensor a, double s, int64_t op);
/* Elements of `a` where the bool tensor `cond` holds, of `b` elsewhere. */
mt_tensor mt_where(mt_tensor cond, mt_tensor a, mt_tensor b);
mt_tensor mt_isfinite(mt_tensor a);
mt_tensor mt_isnan(mt_tensor a);
/* NaN, +inf and -inf replaced by the values given. */
mt_tensor mt_nan_to_num(mt_tensor a, double nan, double posinf, double neginf);
int64_t mt_allclose(mt_tensor a, mt_tensor b, double rtol, double atol);

/* --- nn functional ---------------------------------------------------------- */
/* `bias` may be NULL. */
mt_tensor mt_linear(mt_tensor input, mt_tensor weight, mt_tensor bias);
mt_tensor mt_embedding(mt_tensor weight, mt_tensor indices);
mt_tensor mt_layer_norm(mt_tensor input, mt_tensor weight, mt_tensor bias, double eps);
/* Layer normalization over the trailing dimensions `shape` names; `weight`
 * and `bias` may each be NULL. */
mt_tensor mt_layer_norm_shape(mt_tensor input, const int64_t *shape, int64_t ndim, mt_tensor weight, mt_tensor bias,
                              double eps);
/* Pad the last two dimensions: `left` and `right` on the last, `top` and
 * `bottom` on the one before. `mode` 0 pads with zeros, 1 with copies of the
 * edge, 2 with the reflection about the edge. */
mt_tensor mt_pad(mt_tensor input, int64_t left, int64_t right, int64_t top, int64_t bottom, int64_t mode);
mt_tensor mt_max_pool2d(mt_tensor input, int64_t kernel, int64_t stride, int64_t padding);
/* Root-mean-square normalization over the trailing dimensions `weight` has. */
mt_tensor mt_rms_norm(mt_tensor input, mt_tensor weight, double eps);
/* Over `groups` groups of the channels, dimension 1. */
mt_tensor mt_group_norm(mt_tensor input, int64_t groups, mt_tensor weight, mt_tensor bias, double eps);
/* `input` (N, C, H, W); `bias` may be NULL. The same stride and padding on
 * both spatial dimensions. */
mt_tensor mt_conv2d(mt_tensor input, mt_tensor weight, mt_tensor bias, int64_t stride, int64_t padding,
                    int64_t groups);
mt_tensor mt_conv_transpose2d(mt_tensor input, mt_tensor weight, mt_tensor bias, int64_t stride, int64_t padding,
                              int64_t output_padding, int64_t groups);
mt_tensor mt_avg_pool2d(mt_tensor input, int64_t kernel, int64_t stride);
/* `input` (N, C, H, W) resized to `height` by `width`: nearest-neighbour if
 * `bilinear` is 0, else bilinear without aligned corners. */
mt_tensor mt_interpolate(mt_tensor input, int64_t height, int64_t width, int64_t bilinear);
/* `input` (N, C, H, W) resized to `height` by `width`. `mode` 0 is nearest,
 * 1 bilinear, 2 bicubic, corners not aligned. With `antialias`, bilinear and
 * bicubic filter what they shrink, as Pillow does. */
mt_tensor mt_resize(mt_tensor input, int64_t height, int64_t width, int64_t mode, int64_t antialias);
mt_tensor mt_dropout(mt_tensor input, double p, int64_t training);
/* `logits` is (N, C), `target` is int64 (N); mean reduction. */
mt_tensor mt_cross_entropy(mt_tensor logits, mt_tensor target);
/* The same, with positions whose target is `ignore` left out of the mean. */
mt_tensor mt_cross_entropy_ignoring(mt_tensor logits, mt_tensor target, int64_t ignore);
mt_tensor mt_mse_loss(mt_tensor input, mt_tensor target);
/* Scaled dot-product attention over the last two dimensions, (..., T, D).
 * With `causal`, a position attends only to itself and earlier ones. */
mt_tensor mt_attention(mt_tensor query, mt_tensor key, mt_tensor value, int64_t causal);
/* The same with `mask`, broadcastable to (..., T, S): a bool mask says which
 * keys each query may attend to, a floating one is added to the scores. */
mt_tensor mt_attention_masked(mt_tensor query, mt_tensor key, mt_tensor value, mt_tensor mask, int64_t causal);

/* --- autograd --------------------------------------------------------------- */
void mt_set_requires_grad(mt_tensor t, int64_t requires_grad);
void mt_backward(mt_tensor loss);
/* Backpropagate from a non-scalar `t`, with `grad` as the gradient of the
 * loss with respect to it: what recomputing a checkpointed segment needs. */
void mt_backward_with(mt_tensor t, mt_tensor grad);
/* NULL without an error if the tensor has no gradient yet. */
mt_tensor mt_grad(mt_tensor t);
void mt_zero_grad(mt_tensor t);
/* t += alpha * other, in place and outside the graph. */
void mt_add_inplace(mt_tensor t, mt_tensor other, double alpha);
/* t *= other, in place and outside the graph. */
void mt_mul_inplace(mt_tensor t, mt_tensor other);
/* t += weight * (end - t), in place and outside the graph. */
void mt_lerp_inplace(mt_tensor t, mt_tensor end, double weight);
/* Scale the gradients of `params` together so their total 2-norm is at most
 * `max_norm`; returns that norm as it was before. */
double mt_clip_grad_norm(const mt_tensor *params, int64_t n, double max_norm);

/* --- optimizers ------------------------------------------------------------- */
mt_optim mt_sgd(const mt_tensor *params, int64_t n, double lr, double momentum, double weight_decay);
mt_optim mt_adamw(const mt_tensor *params, int64_t n, double lr, double beta1, double beta2, double eps, double weight_decay);
void mt_optim_step(mt_optim o);
void mt_optim_zero_grad(mt_optim o);
/* Set the learning rate of every parameter group, keeping the optimizer's state. */
void mt_optim_set_lr(mt_optim o, double lr);
/* The parameters, counted across groups in the order given. */
int64_t mt_optim_param_count(mt_optim o);
/* One field of parameter `index`'s state: "step" (an int64 scalar),
 * "exp_avg", "exp_avg_sq" or "max_exp_avg_sq" for AdamW, "momentum_buffer"
 * for SGD. NULL without an error if the parameter has no such state yet, or
 * its optimizer keeps no such field. */
mt_tensor mt_optim_state_get(mt_optim o, int64_t index, const char *field);
/* Set it, making the parameter's state if it has none; a tensor is copied to
 * the parameter's device and dtype. */
void mt_optim_state_set(mt_optim o, int64_t index, const char *field, mt_tensor value);
void mt_optim_free(mt_optim o);

/* --- images ----------------------------------------------------------------- */
/* A PNG, JPEG, BMP, GIF (its first frame), TGA, PSD, HDR or PNM image as a
 * uint8 tensor (C, H, W) on the CPU: with `channels` channels (1 grey, 2 grey
 * and alpha, 3 RGB, 4 RGBA), or as many as it has if `channels` is 0. */
mt_tensor mt_read_image(const char *path, int64_t channels);
/* The same, from the `len` bytes of an image file at `data`. */
mt_tensor mt_decode_image(const uint8_t *data, int64_t len, int64_t channels);
/* Write a uint8 tensor (C, H, W) with 1 to 4 channels, or (H, W), as a PNG,
 * or as a JPEG of `quality` 1 to 100 (without alpha). */
void mt_write_png(const char *path, mt_tensor t);
void mt_write_jpeg(const char *path, mt_tensor t, int64_t quality);

/* --- weight files ----------------------------------------------------------- */
/* Open a .safetensors file. Only its header is read; mt_weights_get reads one
 * tensor's data. */
mt_weights mt_weights_open(const char *path);
int64_t mt_weights_count(mt_weights w);
/* The name of tensor `i`, valid until the file is closed; NULL if out of range. */
const char *mt_weights_name(mt_weights w, int64_t i);
/* The named tensor, on the CPU. A floating-point tensor is answered as
 * float32 unless stored as float64, and an integer one as int64 unless stored
 * as uint8. */
mt_tensor mt_weights_get(mt_weights w, const char *name);
/* The same, in the dtype it is stored as where that is one of the dtype codes
 * (float16 and bfloat16 too); a stored int8, int16 or int32 is int64. */
mt_tensor mt_weights_get_stored(mt_weights w, const char *name);
void mt_weights_free(mt_weights w);
/* A .safetensors file to write: tensors are added by name, then saved. Each is
 * written in its own dtype, from a CPU copy taken when it is added. */
mt_weights_writer mt_weights_writer_new(void);
void mt_weights_writer_add(mt_weights_writer w, const char *name, mt_tensor t);
void mt_weights_writer_save(mt_weights_writer w, const char *path);
void mt_weights_writer_free(mt_weights_writer w);

#ifdef __cplusplus
}
#endif

#endif
