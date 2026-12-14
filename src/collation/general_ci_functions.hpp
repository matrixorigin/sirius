/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

namespace duckdb {
class DatabaseInstance;
}

namespace sirius::collation {

// Registers mo_general_ci_fold and mo_general_ci_sort_key (VARCHAR -> VARCHAR)
// in the embedding DuckDB catalog. DuckDB binds them by name while importing an
// embedded plan; the GPU evaluator runs them, and the CPU implementation keeps
// any DuckDB execution of the same plan identical.
void register_general_ci_functions(duckdb::DatabaseInstance& instance);

}  // namespace sirius::collation
