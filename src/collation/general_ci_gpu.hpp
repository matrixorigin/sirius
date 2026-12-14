/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <memory>

namespace sirius::collation {

// mo_general_ci_fold over a strings column (see general_ci.hpp); NULL stays NULL.
std::unique_ptr<cudf::column> general_ci_fold(cudf::strings_column_view const& input,
                                              cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr);

// mo_general_ci_sort_key over a strings column (see general_ci.hpp); NULL stays NULL.
std::unique_ptr<cudf::column> general_ci_sort_key(cudf::strings_column_view const& input,
                                                  cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr);

}  // namespace sirius::collation
