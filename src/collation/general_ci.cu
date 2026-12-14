/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "collation/general_ci.hpp"
#include "collation/general_ci_gpu.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/detail/offsets_iterator.cuh>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/string_view.cuh>

namespace sirius::collation {
namespace {

uint16_t const host_planes[] = {
#include "collation/general_ci_weights.inc"
};
int8_t const host_plane_row[] = {
#include "collation/general_ci_table.inc"
};
__device__ uint16_t const device_planes[] = {
#include "collation/general_ci_weights.inc"
};
__device__ int8_t const device_plane_row[] = {
#include "collation/general_ci_table.inc"
};
static_assert(sizeof(host_planes) == general_ci_plane_count * 256 * sizeof(uint16_t));
static_assert(sizeof(host_plane_row) == 256);

enum class general_ci_op { fold, sort_key };

template <general_ci_op Op>
struct general_ci_fn {
  cudf::column_device_view d_strings;
  cudf::size_type* d_sizes{};
  char* d_chars{};
  cudf::detail::input_offsetalator d_offsets;

  __device__ void operator()(cudf::size_type idx) const
  {
    if (d_strings.is_null(idx)) {
      if (!d_chars) d_sizes[idx] = 0;
      return;
    }
    auto const text = d_strings.element<cudf::string_view>(idx);
    auto const* in  = reinterpret_cast<uint8_t const*>(text.data());
    auto const n    = static_cast<std::size_t>(text.size_bytes());
    auto* out = d_chars ? reinterpret_cast<uint8_t*>(d_chars + d_offsets[idx]) : nullptr;
    general_ci_table const table{device_planes, device_plane_row};
    auto const length = Op == general_ci_op::fold ? general_ci_fold(table, in, n, out)
                                                  : general_ci_sort_key(table, in, n, out);
    if (!d_chars) d_sizes[idx] = static_cast<cudf::size_type>(length);
  }
};

template <general_ci_op Op>
std::unique_ptr<cudf::column> apply(cudf::strings_column_view const& input,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
{
  if (input.is_empty()) return cudf::make_empty_column(cudf::type_id::STRING);
  auto d_strings = cudf::column_device_view::create(input.parent(), stream);
  auto [offsets, chars] =
    cudf::strings::detail::make_strings_children(general_ci_fn<Op>{*d_strings}, input.size(), stream, mr);
  return cudf::make_strings_column(input.size(),
                                   std::move(offsets),
                                   chars.release(),
                                   input.null_count(),
                                   cudf::copy_bitmask(input.parent(), stream, mr));
}

}  // namespace

general_ci_table general_ci_host_table() { return {host_planes, host_plane_row}; }

std::unique_ptr<cudf::column> general_ci_fold(cudf::strings_column_view const& input,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  return apply<general_ci_op::fold>(input, stream, mr);
}

std::unique_ptr<cudf::column> general_ci_sort_key(cudf::strings_column_view const& input,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  return apply<general_ci_op::sort_key>(input, stream, mr);
}

}  // namespace sirius::collation
