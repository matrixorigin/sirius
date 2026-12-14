/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "collation/general_ci_functions.hpp"

#include "collation/general_ci.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/common/vector_operations/unary_executor.hpp>
#include <duckdb/function/scalar_function.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/parser/parsed_data/create_scalar_function_info.hpp>
#include <duckdb/transaction/meta_transaction.hpp>

namespace sirius::collation {
namespace {

template <std::size_t (*Transform)(general_ci_table, uint8_t const*, std::size_t, uint8_t*)>
void execute(duckdb::DataChunk& args, duckdb::ExpressionState&, duckdb::Vector& result)
{
  auto const table = general_ci_host_table();
  duckdb::UnaryExecutor::Execute<duckdb::string_t, duckdb::string_t>(
    args.data[0], result, args.size(), [&](duckdb::string_t input) {
      auto const* in = reinterpret_cast<uint8_t const*>(input.GetData());
      auto const n   = static_cast<std::size_t>(input.GetSize());
      auto output    = duckdb::StringVector::EmptyString(result, Transform(table, in, n, nullptr));
      Transform(table, in, n, reinterpret_cast<uint8_t*>(output.GetDataWriteable()));
      output.Finalize();
      return output;
    });
}

duckdb::ScalarFunction function(char const* name, duckdb::scalar_function_t body)
{
  return duckdb::ScalarFunction(duckdb::Identifier(name),
                                {duckdb::LogicalType::VARCHAR},
                                duckdb::LogicalType::VARCHAR,
                                std::move(body));
}

}  // namespace

void register_general_ci_functions(duckdb::DatabaseInstance& instance)
{
  auto transaction = duckdb::CatalogTransaction::GetSystemTransaction(instance);
  auto& catalog    = duckdb::Catalog::GetSystemCatalog(instance);
  for (auto const& f : {function(general_ci_fold_name, execute<general_ci_fold>),
                        function(general_ci_sort_key_name, execute<general_ci_sort_key>)}) {
    duckdb::CreateScalarFunctionInfo info(f);
    catalog.CreateFunction(transaction, info);
  }
}

}  // namespace sirius::collation
