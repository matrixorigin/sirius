/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Implementation of sirius/ffi.hpp. This translation unit sees the heavy internal types so
// consumers (e.g. the Rust bindings) never include sirius_context.hpp.

#include "config.hpp"                                    // duckdb::Config::LOG_*
#include "core_functions_extension.hpp"                  // duckdb::CoreFunctionsExtension
#include "duckdb/common/enums/optimizer_type.hpp"        // duckdb::OptimizerType
#include "duckdb/execution/column_binding_resolver.hpp"  // duckdb::ColumnBindingResolver
#include "duckdb/main/client_context.hpp"                // duckdb::ClientContext
#include "duckdb/main/config.hpp"                        // duckdb::DBConfig
#include "duckdb/main/connection.hpp"                    // duckdb::Connection
#include "duckdb/main/database.hpp"                      // duckdb::DuckDB
#include "duckdb/main/prepared_statement_data.hpp"       // duckdb::PreparedStatementData
#include "duckdb/main/query_result.hpp"                  // duckdb::QueryResult
#include "duckdb/main/relation.hpp"                      // duckdb::Relation
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer.hpp"  // duckdb::Optimizer
#include "duckdb/parser/parsed_data/drop_info.hpp"
#include "duckdb/parser/statement/relation_statement.hpp"  // duckdb::RelationStatement
#include "duckdb/planner/planner.hpp"                      // duckdb::Planner
#include "embedding/control.hpp"
#include "embedding/input.hpp"
#include "embedding/native_gpu.hpp"
#include "embedding/plan_bindings.hpp"
#include "embedding/result_gpu.hpp"
#include "embedding/tae_demand.hpp"
#include "exec/arrow_result_stream.hpp"
#include "exec/stream_bind_catalog.hpp"   // sirius::exec::stream_bind_catalog
#include "exec/stream_plan_bindings.hpp"  // sirius::exec::register_stream_source_function
#include "exec/streaming_fragment.hpp"    // sirius::exec::streaming_fragment, fragment_spec
#include "from_substrait.hpp"             // duckdb::SubstraitToDuckDB (compiled into libsirius)
#include "helper/type_conversions.hpp"    // sirius::from_duckdb
#include "log/logging.hpp"                // SIRIUS_LOG_INFO
#include "numeric/decimal_aggregate_bind.hpp"
#include "numeric/decimal_functions.hpp"
#include "collation/general_ci_functions.hpp"
#include "numeric/decimal_import.hpp"
#include "numeric/decimal_plan.hpp"
#include "object_store_scope/registry.hpp"
#include "object_store_scope/scope.hpp"
#include "object_store_scope/settings.hpp"
#include "object_store_scope/validation.hpp"
#include "parquet_extension.hpp"  // duckdb::ParquetExtension
#include "pipeline/gpu_stream_quiescence_error.hpp"
#include "planner/sirius_physical_plan_generator.hpp"  // sirius::planner::sirius_physical_plan_generator
#include "planner/substrait_scan_ranges.hpp"           // sirius::planner::scan_byte_ranges_state
#include "planner/unsupported_optimizers.hpp"
#include "sirius/ffi.hpp"
#include "sirius_config.hpp"   // sirius::sirius_config
#include "sirius_context.hpp"  // duckdb::SiriusContext
#include "sirius_ffi_testing.hpp"
#include "sirius_interface.hpp"
#include "substrait/plan.pb.h"
#include "tae_types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sirius::ffi {

namespace {

constexpr const char* kSiriusStateKey   = "sirius_state";
constexpr duckdb::idx_t kArrowBatchSize = 1u << 20;

// DuckDB view name a plan uses to read input stream `id`.
std::string stream_view_name_of(std::uint64_t id) { return "sirius_stream_" + std::to_string(id); }

// The embedded DuckDB never loads the Sirius extension, so nothing on this path reads the
// SIRIUS_LOG_{BACKEND,DIR,LEVEL} environment the transparent path honors
// (SiriusContextExtensionCallback) — the engine would run with the noop sink and no log would
// reach the embedder. Install the same sink here when the embedder asks for one; without any
// of the variables the sink is left untouched (noop by default).
void install_log_sink_from_env()
{
  auto const* backend_env = std::getenv("SIRIUS_LOG_BACKEND");
  auto const* log_dir_env = std::getenv("SIRIUS_LOG_DIR");
  auto const* level_env   = std::getenv("SIRIUS_LOG_LEVEL");
  if (!backend_env && !log_dir_env && !level_env) { return; }
  // Serialize the complete settings update, including rollback if sink creation fails.
  std::lock_guard log_lock(duckdb::Config::logging_mutex);
  auto previous_backend = duckdb::Config::LOG_BACKEND;
  auto previous_log_dir = duckdb::Config::LOG_DIR;
  auto previous_level   = duckdb::Config::LOG_LEVEL;
  try {
    if (backend_env) { duckdb::Config::LOG_BACKEND = backend_env; }
    if (log_dir_env) { duckdb::Config::LOG_DIR = log_dir_env; }
    if (level_env) { duckdb::Config::LOG_LEVEL = level_env; }
    // With no database, an unknown backend leaves the current sink in place.
    duckdb::install_configured_log_sink(nullptr);
  } catch (...) {
    // Sink construction can throw (for example, if LOG_DIR cannot be created).
    // It happens before set_sink(), so the previous sink is still active.
    duckdb::Config::LOG_BACKEND.swap(previous_backend);
    duckdb::Config::LOG_DIR.swap(previous_log_dir);
    duckdb::Config::LOG_LEVEL.swap(previous_level);
    throw;
  }
}

double elapsed_ms(std::chrono::steady_clock::time_point since)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since)
    .count();
}

// --- Test-only capture pause seam --------------------------------------------------------------

// The installed callable is held through an owning handle so that the mutex only ever guards
// a pointer copy/swap: constructing, copying, invoking and destroying the callable (all of which
// may run user code that installs or clears hooks) happen outside the lock.
std::mutex capture_pause_mutex;
std::shared_ptr<const std::function<void()>> capture_pause_hook;

std::mutex transaction_entry_mutex;
std::shared_ptr<const std::function<void()>> transaction_entry_hook;

// Runs the installed hook (if any) outside the hook mutex, so the hook may itself install or
// clear hooks or touch the Context's thread-safe members.
void run_hook(std::mutex& mutex, std::shared_ptr<const std::function<void()>> const& slot)
{
  std::shared_ptr<const std::function<void()>> hook;
  {
    std::lock_guard lock(mutex);
    hook = slot;
  }
  if (hook) { (*hook)(); }
}

void run_capture_pause_hook() { run_hook(capture_pause_mutex, capture_pause_hook); }
void run_transaction_entry_hook() { run_hook(transaction_entry_mutex, transaction_entry_hook); }

// --- ObjectStoreConfig checks ------------------------------------------------------------------
//
// Run at put_object_store() and at the object-store factory without object-store network
// access or backend-resource creation. CA readability may access the local filesystem.
// Errors name the field and a fixed reason, never its value. Authentication, TLS and
// network failures are reported when a snapshot is used.

// Options the IO backend cannot honor are refused rather than ignored. At this tree the only
// registered backend is the Sirius stack (uring + REST), whatever the configuration selects: no
// S3-over-RDMA backend exists.
constexpr sirius::object_store_scope::capabilities kBackendCapabilities{};

sirius::object_store_scope::settings to_settings(const ObjectStoreConfig& cfg)
{
  return {.endpoint       = cfg.endpoint,
          .region         = cfg.region,
          .access_key     = cfg.access_key,
          .secret_key     = cfg.secret_key,
          .session_token  = cfg.session_token,
          .transport      = static_cast<std::uint32_t>(cfg.transport),
          .signing_mode   = static_cast<std::uint32_t>(cfg.signing_mode),
          .ca_bundle_path = cfg.ca_bundle_path,
          .uri_prefix     = cfg.uri_prefix};
}

[[noreturn]] void throw_violation(const sirius::object_store_scope::violation& refused)
{
  throw std::invalid_argument("ObjectStoreConfig." + std::string{refused.field} + ": " +
                              sirius::object_store_scope::describe(refused));
}

void check_object_store(const ObjectStoreConfig& cfg)
{
  if (auto const refused =
        sirius::object_store_scope::check_settings(to_settings(cfg), kBackendCapabilities)) {
    throw_violation(*refused);
  }
}

// Publishes `cfg` on `registry` for the scope its uri_prefix names; a refused field throws. The
// registry keeps `cfg` itself as the owner of the entry, so a lookup returns the published
// pointer. The caller keeps its own reference across the call.
void publish_snapshot(sirius::object_store_scope::registry& registry,
                      const std::shared_ptr<ObjectStoreConfig>& cfg)
{
  auto const result = registry.publish(
    std::make_shared<const sirius::object_store_scope::settings>(to_settings(*cfg)),
    cfg,
    kBackendCapabilities);
  if (result.refused) { throw_violation(*result.refused); }
}

// The FFI texts of the refusals; each starts with the stable reason token.
[[noreturn]] void throw_refusal(const sirius::object_store_scope::refusal& refused)
{
  using sirius::object_store_scope::refusal_kind;
  switch (refused.kind) {
    case refusal_kind::unconfigured:
      throw sirius::invalid_input_exception(
        "object_store_unconfigured: the plan reads '{}' from an object store or through an Iceberg "
        "metadata path, but this Context has no object-store snapshot (Context::put_object_store)",
        refused.item);
    case refusal_kind::unmatchable_key:
      throw sirius::invalid_input_exception(
        "object_store_scope: '{}' names a key segment that cannot be matched byte-for-byte "
        "against the published uri_prefix set",
        refused.item);
    case refusal_kind::out_of_scope:
      throw sirius::invalid_input_exception(
        "object_store_scope: the plan reads '{}', outside every published uri_prefix",
        refused.item);
    case refusal_kind::route_unavailable:
      throw sirius::invalid_input_exception(
        "object_store_route_unavailable: the plan reads '{}' from an object store; native "
        "object-store reads are not yet served on the FFI path",
        refused.item);
  }
  throw sirius::invalid_input_exception(
    std::string{sirius::object_store_scope::token_of(refused.kind)});
}

// A plan that reads from an object store is refused here, before DuckDB's consumer can bind the
// read: without a snapshot there is nothing to serve it with; outside the snapshot's namespace
// the read is out of scope; and until the native object-store route lands, a configured context
// refuses too rather than letting the read reach a legacy path/default route. An offending S3
// item is shown as `s3://<redacted>`, any other item in redacted form; no secret lookup and no
// network access happen. Each message starts with a stable reason token.
void refuse_remote_reads(const std::vector<std::string>& remote_paths,
                         const sirius::object_store_scope::scope_set& set)
{
  if (auto const refused = sirius::object_store_scope::classify_remote_reads(set, remote_paths)) {
    throw_refusal(*refused);
  }
}

// Lower a Substrait plan to a bound+optimized DuckDB LogicalOperator. `scopes` is the set of
// object-store snapshots the execution captured when its binding began (empty = none).
sirius::exec::bound_plan lower_substrait(
  duckdb::Connection& conn,
  const std::string& substrait_plan,
  const sirius::object_store_scope::scope_set& scopes,
  duckdb::shared_ptr<duckdb::SubstraitExtensionHandler> extensions = {})
{
  auto& client = *conn.context;

  // Byte-ranged parquet splits ride the plan's LocalFiles items, but DuckDB's consumer and
  // parquet binding cannot carry them — extract into a per-plan state the physical plan
  // generator consumes. Always replaced (and removed when this plan has none), so a stale
  // registry can never leak a previous plan's ranges into this one. The same parse lists the
  // plan's remote reads, which are refused or scoped before anything binds them.
  client.registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
  auto inputs = sirius::planner::inspect_scan_plan_inputs(substrait_plan);
  refuse_remote_reads(inputs.remote_paths, scopes);
  if (!inputs.byte_ranges.empty()) {
    client.registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(
        std::move(inputs.byte_ranges)));
  }

  duckdb::SubstraitToDuckDB transformer(
    conn.context, substrait_plan, /*json=*/false, /*acquire_lock=*/true, extensions);
  auto relation = transformer.TransformPlan();

  duckdb::Planner planner(client);
  planner.CreatePlan(duckdb::make_uniq<duckdb::RelationStatement>(relation));

  auto prepared =
    duckdb::make_shared_ptr<duckdb::PreparedStatementData>(duckdb::StatementType::SELECT_STATEMENT);
  prepared->names     = planner.names;
  prepared->types     = planner.types;
  prepared->value_map = std::move(planner.value_map);

  auto logical_plan = std::move(planner.plan);
  if (extensions) mo_decimal::rewrite_exact_comparisons(logical_plan, client);
  // MO already optimized this logical plan. DuckDB's ordinary comparison
  // folding/coercion cannot interpret private coefficient carriers or scales.
  if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(client) && !extensions) {
    duckdb::Optimizer optimizer(*planner.binder, client);
    logical_plan = optimizer.Optimize(std::move(logical_plan));
  }
  logical_plan->ResolveOperatorTypes();
  if (extensions) prepared->types = logical_plan->types;
  duckdb::ColumnBindingResolver resolver;
  duckdb::ColumnBindingResolver verifier(true);
  verifier.VisitOperator(*logical_plan);
  resolver.VisitOperator(*logical_plan);

  return {std::move(logical_plan), std::move(prepared)};
}

// Run `body` in a transaction on `conn`; a failed rollback does not replace body's error.
// `serial` is held throughout because every Fragment of a Context shares `conn`, and a second
// BEGIN on it fails (and invalidates the open transaction) instead of waiting.
template <typename Body>
void in_transaction(std::mutex& serial, duckdb::Connection& conn, Body&& body)
{
  run_transaction_entry_hook();
  std::lock_guard<std::mutex> lock(serial);
  conn.BeginTransaction();
  try {
    body();
  } catch (...) {
    try {
      conn.Rollback();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
    throw;
  }
  conn.Commit();
}

}  // namespace

// PIMPL: holds the engine + embedded DuckDB using DuckDB's own smart pointers
// (duckdb::shared_ptr, so the SiriusContext can register as a ClientContextState).
struct Context::Impl {
  duckdb::shared_ptr<duckdb::SiriusContext> context;
  duckdb::unique_ptr<duckdb::DuckDB> db;
  duckdb::unique_ptr<duckdb::Connection> conn;
  // Serializes transactions on `conn`; see in_transaction().
  std::mutex conn_mutex;
  // The published scope set. An execution captures the current set when its binding begins,
  // inside the connection transaction; object-store I/O routing is not implemented here. No
  // registry lock is held while conn_mutex is taken.
  sirius::object_store_scope::registry object_store;
  //! stream_bind_catalog: also in registered_state; held here past registered_state resets.
  duckdb::shared_ptr<sirius::exec::stream_bind_catalog> stream_catalog;
  duckdb::shared_ptr<sirius::embedding::embedded_bind_catalog> embedded_catalog;
  std::size_t embedded_metadata_capacity{256u << 20};
  std::size_t embedded_tae_host_staging{64u << 20};
  uint32_t embedded_gpu_streams{2};

  void bring_up(const sirius::parsed_sirius_config& config, bool require_single_gpu = false)
  {
    install_log_sink_from_env();
    embedded_metadata_capacity = config.get_embedding_config().metadata_capacity_bytes;
    embedded_tae_host_staging  = config.get_embedding_config().tae_host_staging_bytes;
    context                    = duckdb::make_shared_ptr<duckdb::SiriusContext>();
    context->initialize(config, [require_single_gpu](const sirius::sirius_config& resolved) {
      if (!require_single_gpu) { return; }
      auto const& spaces = resolved.get_memory_space_configs();
      if (std::count_if(spaces.begin(), spaces.end(), [](auto const& space) {
            return std::holds_alternative<cucascade::memory::gpu_memory_space_config>(space);
          }) != 1) {
        throw embedding::failure(SIRIUS_UNSUPPORTED,
                                 "native embedding requires exactly one configured GPU");
      }
    });

    // Substrait lowering uses core functions and resolves local_files reads to parquet_scan.
    // This context already owns an initialized Sirius runtime. Loading the
    // generated extension list would construct a second runtime and mutate
    // process-wide allocators/configuration behind the embedding owner.
    duckdb::DBConfig duckdb_config;
    duckdb_config.options.load_extensions = false;
    db = duckdb::make_uniq<duckdb::DuckDB>(nullptr, &duckdb_config);
    db->LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db->LoadStaticExtension<duckdb::ParquetExtension>();
    mo_decimal::register_scalar_functions(*db->instance);
    collation::register_general_ci_functions(*db->instance);
    mo_decimal::register_aggregate_functions(*db->instance);
    // Cache parquet footers across binds. The Substrait consumer builds the plan through the
    // Relation API, which re-binds the whole subtree at every level, so a read of one file is
    // bound once per operator above it; with the cache off each bind re-parses the footer and
    // re-derives the column statistics (~0.5 s per bind for a 25 GB, 5k-row-group TPC-H SF100
    // lineitem: Q21 spent 10 s lowering against 4.6 s executing). Set the option at the
    // database level so every connection on this private DuckDB instance inherits it.
    // This DuckDB instance is private to the engine, and the cache validates file mtimes.
    duckdb::DBConfig::GetConfig(*db->instance)
      .SetOptionByName("parquet_metadata_cache", duckdb::Value::BOOLEAN(true));
    conn = duckdb::make_uniq<duckdb::Connection>(*db);
    // Register the engine on the connection and disable DuckDB optimizer rewrites this
    // no-fallback FFI path cannot safely execute.
    auto& client = *conn->context;
    client.registered_state->Insert(kSiriusStateKey, context);
    // Per-connection Sirius state (guard depths, capture bookkeeping) for the
    // embedded connection, mirroring OnConnectionOpened on the transparent path.
    client.registered_state->Insert("sirius_connection_state",
                                    duckdb::make_shared_ptr<duckdb::SiriusConnectionState>());

    // Fragment bind path: register catalog + sirius_stream_source before any plan binds.
    client.registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey,
                                    duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>());
    sirius::exec::register_stream_source_function(*db->instance);
    embedded_catalog = duckdb::make_shared_ptr<sirius::embedding::embedded_bind_catalog>();
    client.registered_state->Insert(sirius::embedding::embedded_bind_catalog::key,
                                    embedded_catalog);
    sirius::embedding::register_embedded_read_functions(*db->instance);
    duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
      client, duckdb::SetScope::LOCAL, duckdb::Value::BOOLEAN(true));
    auto& disabled = duckdb::DBConfig::GetConfig(client).options.disabled_optimizers;
    disabled.insert(duckdb::OptimizerType::IN_CLAUSE);
    disabled.insert(duckdb::OptimizerType::COMPRESSED_MATERIALIZATION);
    disabled.insert(sirius::planner::unsupported_optimizers.begin(),
                    sirius::planner::unsupported_optimizers.end());
    // Keep this FFI-only restriction until its no-fallback execution path has
    // dedicated GPU_VALUES coverage.
    disabled.insert(duckdb::OptimizerType::STATISTICS_PROPAGATION);
    disabled.insert(duckdb::OptimizerType::COLUMN_LIFETIME);
    // Rewrites an ORDER BY ... LIMIT parquet scan into a semi-join on virtual
    // file_index/file_row_number columns the GPU scan drops.
    disabled.insert(duckdb::OptimizerType::LATE_MATERIALIZATION);
  }
};

Context::Context() : impl_(std::make_unique<Impl>())
{
  sirius::parsed_sirius_config config;
  impl_->bring_up(config);
}

Context::Context(const std::string& config_path) : impl_(std::make_unique<Impl>())
{
  auto config = sirius::parsed_sirius_config::from_file(config_path);
  impl_->bring_up(config);
}

Context::Context(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::shared_ptr<ObjectStoreConfig> Context::object_store_config_for(std::string_view uri) const
{
  auto const resolved = impl_->object_store.lookup(uri);
  if (resolved.refused) { throw_refusal(*resolved.refused); }
  if (!resolved.hit) { return nullptr; }
  return std::static_pointer_cast<ObjectStoreConfig>(resolved.hit->owner);
}

void Context::put_object_store(std::shared_ptr<ObjectStoreConfig> cfg) const
{
  if (!cfg) { throw std::invalid_argument("object_store: put_object_store requires a snapshot"); }
  publish_snapshot(impl_->object_store, cfg);
  SIRIUS_LOG_INFO("[sirius_ffi] object store snapshot published for {} scope",
                  cfg->uri_prefix.empty() ? "the default" : "a prefixed");
}

void Context::drop_object_store(std::string_view uri_prefix) const
{
  auto const result = impl_->object_store.drop(uri_prefix);
  if (result.refused) { throw_violation(*result.refused); }
  if (result.published) {
    SIRIUS_LOG_INFO("[sirius_ffi] object store snapshot dropped for {} scope",
                    uri_prefix.empty() ? "the default" : "a prefixed");
  }
}

std::shared_ptr<ObjectStoreConfig> ObjectStoreConfig::with_credentials(
  const std::string& new_access_key,
  const std::string& new_secret_key,
  const std::string& new_session_token) const
{
  return std::make_shared<ObjectStoreConfig>(ObjectStoreConfig{.endpoint       = endpoint,
                                                               .region         = region,
                                                               .access_key     = new_access_key,
                                                               .secret_key     = new_secret_key,
                                                               .session_token  = new_session_token,
                                                               .transport      = transport,
                                                               .signing_mode   = signing_mode,
                                                               .ca_bundle_path = ca_bundle_path,
                                                               .uri_prefix     = uri_prefix});
}

// Defined here, where the heavy types are complete: destroying `impl_` tears down
// the embedded DuckDB and the initialized engine.
Context::~Context() = default;
std::size_t Context::embedded_metadata_capacity_bytes() const noexcept
{
  return impl_->embedded_metadata_capacity;
}
std::size_t Context::embedded_tae_host_staging_bytes() const noexcept
{
  return impl_->embedded_tae_host_staging;
}
bool Context::embedded_runtime_available() const noexcept
{
  return impl_->context->get_runtime_health() == duckdb::SiriusContext::runtime_health::OK;
}

struct EmbeddedPrepared::Impl {
  Context::Impl* context{};
  duckdb::shared_ptr<sirius::sirius_prepared_statement_data> plan;
  std::vector<std::string> views;
  std::shared_ptr<embedding::tae_demand_controller> tae_demand;
  std::unique_ptr<duckdb::SiriusContext::StandaloneQueryScope> scope;
  std::unique_ptr<sirius::sirius_interface> interface;
  std::unique_ptr<sirius::sirius_engine> engine;
  std::shared_ptr<embedding::result_publisher> publisher;
  bool cleaned{false};

  void finish()
  {
    if (cleaned) return;
    if (tae_demand) tae_demand->close();
    if (publisher) publisher->stop();
    if (scope) scope->finish();
    publisher.reset();
    engine.reset();
    interface.reset();
    scope.reset();
    plan.reset();
    auto& conn = *context->conn;
    try {
      conn.BeginTransaction();
      for (auto const& name : views) {
        duckdb::DropInfo drop;
        drop.type = duckdb::CatalogType::VIEW_ENTRY;
        drop.SetQualifiedName(TEMP_CATALOG, DEFAULT_SCHEMA, duckdb::Identifier(name));
        drop.if_not_found = duckdb::OnEntryNotFound::RETURN_NULL;
        duckdb::Catalog::GetCatalog(*conn.context, TEMP_CATALOG).DropEntry(*conn.context, drop);
      }
      conn.Commit();
      context->embedded_catalog->clear();
      cleaned = true;
    } catch (...) {
      try {
        conn.Rollback();
      } catch (...) {
      }
      context->embedded_catalog->clear();
      throw;
    }
  }

  ~Impl() = default;
};
EmbeddedPrepared::EmbeddedPrepared(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
EmbeddedPrepared::~EmbeddedPrepared()
{
  if (!impl_) return;
  try {
    impl_->finish();
  } catch (...) {
    impl_->context->context->mark_runtime_unavailable();
    // Preserve the complete ownership graph when the noexcept backstop cannot
    // prove cleanup; destroying individual members would undo quarantine.
    (void)impl_.release();
  }
}
void EmbeddedPrepared::finish() { impl_->finish(); }
void EmbeddedPrepared::run(std::stop_token stop, std::chrono::steady_clock::time_point deadline)
{
  try {
    impl_->engine->execute(stop, deadline);
    impl_->publisher->finish();
  } catch (...) {
    auto original = std::current_exception();
    try {
      impl_->publisher->stop();  // Fatal publisher quiescence overrides an ordinary engine error.
    } catch (...) {
      impl_->context->context->mark_runtime_unavailable();
      throw;
    }
    std::rethrow_exception(original);
  }
}

namespace {
std::atomic<uint64_t> embedded_generation{1};
duckdb::LogicalType embedded_type(sirius::embedding::owned_column const& column, bool exact = false)
{
  if (exact && (column.oid == 32 || column.oid == 33 || column.oid == 34))
    return mo_decimal::duckdb_type(
      logical_type::make_mo_decimal({static_cast<uint16_t>(column.oid == 32   ? 64
                                                           : column.oid == 33 ? 128
                                                                              : 256),
                                     static_cast<uint8_t>(column.width),
                                     static_cast<uint8_t>(column.scale)},
                                    column.nullable));
  tae::MOType type{};
  type.oid   = static_cast<uint8_t>(column.oid);
  type.width = column.width;
  type.scale = column.scale;
  return tae::MOTypeToDuckDB(type);
}

std::string embedded_view_name(uint64_t generation, uint64_t binding_id)
{
  return "sirius_embedded_g" + std::to_string(generation) + "_b" + std::to_string(binding_id);
}

std::string rewrite_embedded_reads(std::string const& bytes, uint64_t generation)
{
  substrait::Plan plan;
  if (!plan.ParseFromString(bytes)) throw std::runtime_error("invalid serialized Substrait plan");
  std::function<void(duckdb::google::protobuf::Message*)> visit;
  visit = [&](duckdb::google::protobuf::Message* message) {
    if (message->GetDescriptor()->full_name() == "substrait.ReadRel") {
      auto* read = static_cast<substrait::ReadRel*>(message);
      if (read->has_named_table() && read->named_table().names_size() == 2 &&
          read->named_table().names(0) == "__sirius_embedded_v1") {
        auto id = static_cast<uint64_t>(std::stoull(read->named_table().names(1)));
        read->mutable_named_table()->clear_names();
        read->mutable_named_table()->add_names(embedded_view_name(generation, id));
      }
    }
    auto const* reflection = message->GetReflection();
    std::vector<const duckdb::google::protobuf::FieldDescriptor*> fields;
    reflection->ListFields(*message, &fields);
    for (auto const* field : fields) {
      if (field->cpp_type() != duckdb::google::protobuf::FieldDescriptor::CPPTYPE_MESSAGE) continue;
      if (field->is_repeated()) {
        for (int i = 0; i < reflection->FieldSize(*message, field); ++i)
          visit(reflection->MutableRepeatedMessage(message, field, i));
      } else {
        visit(reflection->MutableMessage(message, field));
      }
    }
  };
  visit(&plan);
  return plan.SerializeAsString();
}
}  // namespace

std::unique_ptr<EmbeddedPrepared> Context::prepare_embedded(const std::string& bytes,
                                                            embedding::query_state const& query,
                                                            embedding::input_registry& inputs)
{
  if (!embedded_runtime_available())
    throw embedding::failure(SIRIUS_GPU_UNAVAILABLE, "native runtime is unavailable");
  bool exact = mo_decimal::uses_exact_decimal(bytes);
  auto native_bytes =
    exact ? mo_decimal::normalize_exact_substrait(bytes, query.metadata_bytes) : bytes;
  impl_->embedded_catalog->clear();
  auto const generation = embedded_generation.fetch_add(1, std::memory_order_relaxed);
  auto const has_tae = std::any_of(query.bindings.begin(), query.bindings.end(), [](auto const& b) {
    return b.source_kind == SIRIUS_READ_TAE;
  });
  auto tae_host_budget = has_tae ? std::make_shared<embedding::buffer_budget>(
                                     impl_->embedded_tae_host_staging,
                                     std::max<std::size_t>(2, 2 * impl_->embedded_gpu_streams))
                                 : nullptr;
  auto tae_demand      = has_tae
                           ? embedding::make_tae_demand_controller(impl_->embedded_gpu_streams,
                                                              tae_host_budget,
                                                              impl_->embedded_tae_host_staging,
                                                              query.stats)
                           : nullptr;
  impl_->conn->BeginTransaction();
  std::vector<std::string> views;
  std::unique_ptr<EmbeddedPrepared::Impl> owner;
  try {
    for (auto const& read : query.bindings) {
      embedding::embedded_binding binding;
      for (auto const& column : read.columns) {
        binding.names.push_back(column.logical.name);
        binding.types.push_back(embedded_type(column.logical, exact));
      }
      const char* function = nullptr;
      if (read.source_kind == SIRIUS_READ_MO) {
        auto found = std::find_if(inputs.reads.begin(), inputs.reads.end(), [&](auto const& input) {
          return input->id == read.binding_id;
        });
        if (found == inputs.reads.end()) throw std::runtime_error("missing MO input binding");
        binding.input = *found;
        function      = embedding::embedded_mo_function;
      } else {
        auto tae_bind = std::make_shared<tae::TAEScanBindData>();
        try {
          tae::ParseManifestBytes(read.manifest, read.data_root, *tae_bind);
        } catch (std::exception const& e) {
          throw embedding::failure(SIRIUS_INVALID_ARGUMENT, e.what());
        }
        if (tae_bind->db_name != read.database_name || tae_bind->table_name != read.table_name ||
            tae_bind->all_col_names.size() != read.columns.size())
          throw embedding::failure(SIRIUS_INVALID_ARGUMENT,
                                   "TAE manifest identity or schema mismatch");
        for (std::size_t i = 0; i < read.columns.size(); ++i) {
          auto const& expected = read.columns[i];
          if (tae_bind->all_col_names[i] != expected.logical.name ||
              tae_bind->all_col_mo_oids[i] != expected.logical.oid ||
              tae_bind->all_col_widths[i] != expected.logical.width ||
              tae_bind->all_col_scales[i] != expected.logical.scale ||
              tae_bind->all_col_seqnums[i] != expected.sequence_number)
            throw embedding::failure(SIRIUS_INVALID_ARGUMENT,
                                     "TAE manifest column binding mismatch");
        }
        binding.tae_host_budget = tae_host_budget;
        binding.tae_demand      = tae_demand;
        binding.tae             = std::move(tae_bind);
        function                = embedding::embedded_tae_function;
      }
      impl_->embedded_catalog->declare(read.binding_id, std::move(binding));
      auto view_name = embedded_view_name(generation, read.binding_id);
      auto relation  = impl_->conn->TableFunction(
        function, {duckdb::Value::BIGINT(static_cast<int64_t>(read.binding_id))});
      relation->CreateView(duckdb::Identifier(view_name), true, true);
      views.push_back(std::move(view_name));
    }
    auto rewritten = rewrite_embedded_reads(native_bytes, generation);
    auto lowered   = lower_substrait(*impl_->conn,
                                   rewritten,
                                   *impl_->object_store.capture(),
                                   exact ? mo_decimal::make_import_handler(rewritten) : nullptr);
    if (lowered.prepared->names.size() != query.contract->outputs.size() ||
        lowered.prepared->types.size() != query.contract->outputs.size())
      throw embedding::failure(SIRIUS_INVALID_ARGUMENT,
                               "prepared output schema does not match query contract");
    for (std::size_t i = 0; i < query.contract->outputs.size(); ++i) {
      auto expected = embedded_type(query.contract->outputs[i], exact);
      if (exact)
        if (auto tagged = mo_decimal::from_duckdb_type(lowered.prepared->types[i]);
            tagged && !tagged->is_mo_decimal())
          expected = mo_decimal::duckdb_type(
            sirius::from_duckdb(expected).with_nullability(query.contract->outputs[i].nullable));
      if (lowered.prepared->names[i] != query.contract->outputs[i].name ||
          lowered.prepared->types[i] != expected)
        throw embedding::failure(SIRIUS_INVALID_ARGUMENT,
                                 "prepared output schema does not match query contract");
    }
    auto physical = sirius::planner::sirius_physical_plan_generator(*impl_->conn->context)
                      .create_plan(std::move(lowered.plan));
    owner             = std::make_unique<EmbeddedPrepared::Impl>();
    owner->context    = impl_.get();
    owner->tae_demand = std::move(tae_demand);
    owner->cleaned    = true;  // The surrounding transaction still owns the new views.
    owner->plan       = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
      std::move(lowered.prepared), std::move(physical));
    owner->views = std::move(views);
    impl_->conn->Commit();
    owner->cleaned = false;
    auto hosts     = impl_->context->get_memory_manager().get_memory_spaces_for_tier(
      cucascade::memory::Tier::HOST);
    if (hosts.empty()) throw embedding::failure(SIRIUS_RESOURCE_EXHAUSTED, "no native host pool");
    auto& host = *const_cast<cucascade::memory::memory_space*>(hosts.front());
    query.results->activate(embedding::make_native_input_pool(host, embedding::result_window));
    owner->scope = std::make_unique<duckdb::SiriusContext::StandaloneQueryScope>(
      *impl_->context, *impl_->conn->context, "native_embedded");
    owner->interface = std::make_unique<sirius::sirius_interface>(
      *impl_->conn->context, std::optional<std::string>("native_embedded"));
    owner->engine =
      std::make_unique<sirius::sirius_engine>(*impl_->conn->context, owner->scope->query_id());
    owner->engine->set_execution_stats(query.stats);
    owner->publisher = std::make_shared<embedding::result_publisher>(
      query.results,
      query.contract->outputs,
      std::max<std::size_t>(2, 2 * impl_->embedded_gpu_streams),
      query.stop.get_token(),
      query.deadline,
      [engine = owner->engine.get()](std::exception_ptr error) {
        engine->report_execution_error(error);
      });
    auto subtree = std::move(owner->plan->sirius_physical_plan);
    auto sink    = duckdb::make_uniq<embedding::native_result_sink>(
      subtree->types, subtree->estimated_cardinality, owner->publisher);
    sink->children.push_back(std::move(subtree));
    owner->engine->initialize(std::move(sink));
    // All progress reservations must fit before external producers may allocate.
    embedding::activate_native_inputs(inputs, host);
    return std::unique_ptr<EmbeddedPrepared>(new EmbeddedPrepared(std::move(owner)));
  } catch (...) {
    auto original = std::current_exception();
    try {
      std::rethrow_exception(original);
    } catch (pipeline::gpu_stream_quiescence_error const&) {
      impl_->context->mark_runtime_unavailable();
    } catch (duckdb::SiriusBeginWindowFailureException const&) {
      impl_->context->mark_runtime_unavailable();
    } catch (duckdb::SiriusRuntimeUnavailableException const&) {
      impl_->context->mark_runtime_unavailable();
    } catch (...) {
    }
    if (!embedded_runtime_available()) {
      (void)owner.release();
      throw embedding::failure(SIRIUS_GPU_UNAVAILABLE, "native preparation poisoned the runtime");
    }
    if (owner) {
      try {
        owner->finish();
      } catch (...) {
        impl_->context->mark_runtime_unavailable();
        (void)owner.release();
        throw embedding::failure(SIRIUS_GPU_UNAVAILABLE,
                                 "native preparation cleanup could not prove quiescence");
      }
    }
    try {
      impl_->conn->Rollback();
    } catch (...) {
    }
    impl_->embedded_catalog->clear();
    std::rethrow_exception(original);
  }
}

Context::Context(const std::string& config_path, uint32_t gpu_pipeline_threads)
  : impl_(std::make_unique<Impl>())
{
  impl_->embedded_gpu_streams = gpu_pipeline_threads;
  auto config                 = sirius::parsed_sirius_config::from_file(config_path)
                  .with_gpu_pipeline_executor_threads(gpu_pipeline_threads);
  impl_->bring_up(config, true);
}

void Context::execute_substrait(const std::string& plan, std::uintptr_t out_stream_addr)
{
  auto& client = *impl_->conn->context;

  // Binding (catalog lookups), optimization, and GPU execution all need an active
  // transaction: scans read DuckDB MVCC state through it. GPU execution is eager (the result
  // is materialized), so the transaction can close before the Arrow stream is consumed.
  duckdb::unique_ptr<duckdb::QueryResult> result;
  // Phase timings (lowering / physical planning / GPU execution), logged per query: the embedder
  // only sees the total, and the query window in the telemetry covers execution alone.
  double lower_ms = 0, plan_ms = 0, execute_ms = 0;
  std::shared_ptr<const sirius::object_store_scope::scope_set> snapshot;
  in_transaction(impl_->conn_mutex, *impl_->conn, [&] {
    // Captured once the transaction is held and before any binding consumes credentials: a
    // call still queued before this boundary may observe a later publication.
    snapshot = impl_->object_store.capture();
    run_capture_pause_hook();
    // The same result path as a zero-output Fragment.
    sirius::exec::fragment_spec spec;
    spec.plan_source = [&](duckdb::ClientContext&) {
      auto const lower_started = std::chrono::steady_clock::now();
      auto bound               = lower_substrait(*impl_->conn, plan, *snapshot);
      lower_ms                 = elapsed_ms(lower_started);
      return bound;
    };
    sirius::exec::streaming_fragment fragment(client, std::move(spec));
    auto const plan_started = std::chrono::steady_clock::now();
    fragment.build();
    plan_ms = elapsed_ms(plan_started) - lower_ms;

    auto const execute_started = std::chrono::steady_clock::now();
    fragment.run();
    result     = fragment.take_result();
    execute_ms = elapsed_ms(execute_started);
  });
  SIRIUS_LOG_INFO(
    "[sirius_ffi] execute_substrait: lower {:.1f} ms, plan {:.1f} ms, execute {:.1f} ms",
    lower_ms,
    plan_ms,
    execute_ms);

  sirius::exec::export_arrow_result(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), kArrowBatchSize);
}

std::unique_ptr<Context> make_context() { return std::make_unique<Context>(); }

std::unique_ptr<Context> make_context_from_config(const std::string& config_path)
{
  return std::make_unique<Context>(config_path);
}

std::unique_ptr<Context> make_context_from_config(const std::string& config_path,
                                                  std::shared_ptr<ObjectStoreConfig> cfg)
{
  // Reject invalid settings before bring_up(). Publication rechecks them afterward,
  // so a CA file that changes during bring-up can still cause a later rejection.
  auto config = config_path.empty() ? sirius::parsed_sirius_config{}
                                    : sirius::parsed_sirius_config::from_file(config_path);
  if (cfg) { check_object_store(*cfg); }
  auto impl = std::make_unique<Context::Impl>();
  impl->bring_up(config);
  if (cfg) { publish_snapshot(impl->object_store, cfg); }
  return std::unique_ptr<Context>(new Context(std::move(impl)));
}

// ---------------------------------------------------------------------------
// Fragment
// ---------------------------------------------------------------------------

// PIMPL around one streaming_fragment.
struct Fragment::Impl {
  explicit Impl(Context::Impl& ctx) : ctx(ctx) {}

  Context::Impl& ctx;

  // An input stream declared before build(). type_names are parsed at build(), inside a
  // transaction, because parsing may need a catalog lookup.
  struct declared_input {
    std::vector<std::string> names;
    std::vector<std::string> type_names;
    std::set<sirius::exec::sender_id_t> expected_senders;
    std::optional<std::uint64_t> estimated_rows;
  };

  std::map<sirius::exec::stream_id_t, declared_input> inputs;
  std::vector<sirius::exec::stream_id_t> outputs;
  bool broadcast_outputs{false};
  std::vector<int> hash_key_columns;

  // One streaming_fragment for both terminals. Empty outputs is a RESULT_COLLECTOR.
  std::unique_ptr<sirius::exec::streaming_fragment> fragment;
  // Scope set captured for this execution. An empty set is unconfigured; a null handle
  // means no capture has been stored.
  std::shared_ptr<const sirius::object_store_scope::scope_set> object_store;

  void require_not_built(const char* what) const
  {
    if (fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: ") + what +
                                            " must be called before build()");
    }
  }

  void require_built(const char* what) const
  {
    if (!fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: build() must run before ") +
                                            what);
    }
  }

  std::map<sirius::exec::stream_id_t, sirius::exec::stream_input_spec> resolve_inputs() const
  {
    std::map<sirius::exec::stream_id_t, sirius::exec::stream_input_spec> resolved;
    for (const auto& [id, declared] : inputs) {
      sirius::exec::stream_input_spec spec;
      spec.names = declared.names;
      spec.types.reserve(declared.type_names.size());
      for (const auto& type_name : declared.type_names) {
        spec.types.push_back(
          sirius::from_duckdb(duckdb::TransformStringToLogicalType(type_name, *ctx.conn->context)));
      }
      spec.expected_senders = declared.expected_senders;
      if (spec.expected_senders.empty()) { spec.expected_senders.insert(0); }
      spec.estimated_rows = declared.estimated_rows;
      resolved.emplace(id, std::move(spec));
    }
    return resolved;
  }

  // CREATE OR REPLACE VIEW sirius_stream_<id> AS SELECT * FROM sirius_stream_source(<id>)
  // Needs an open transaction, and the ids declared in the stream_bind_catalog so the view's
  // SELECT binds: call it from the plan source, which streaming_fragment::build() runs after
  // declaring them.
  void create_stream_views()
  {
    for (const auto& [id, _] : inputs) {
      const auto view_name = stream_view_name_of(id);
      const auto sql       = "CREATE OR REPLACE VIEW main." + view_name + " AS SELECT * FROM " +
                       std::string(sirius::exec::kStreamSourceFunctionName) + "(" +
                       std::to_string(id) + ")";
      auto res = ctx.conn->Query(sql);
      if (res->HasError()) { res->ThrowError(); }
    }
  }
};

Fragment::Fragment(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Fragment::~Fragment() = default;

void Fragment::declare_input_column(std::uint64_t stream_id,
                                    const std::string& name,
                                    const std::string& type)
{
  impl_->require_not_built("declare_input_column");
  auto& d = impl_->inputs[stream_id];
  d.names.push_back(name);
  d.type_names.push_back(type);
}

void Fragment::declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_not_built("declare_input_sender");
  impl_->inputs[stream_id].expected_senders.insert(sender_id);
}

void Fragment::declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows)
{
  impl_->require_not_built("declare_input_cardinality");
  impl_->inputs[stream_id].estimated_rows = rows;
}

void Fragment::declare_output(std::uint64_t stream_id)
{
  impl_->require_not_built("declare_output");
  auto& outs = impl_->outputs;
  if (std::find(outs.begin(), outs.end(), stream_id) != outs.end()) {
    throw sirius::invalid_input_exception("Fragment: duplicate output stream id " +
                                          std::to_string(stream_id));
  }
  outs.push_back(stream_id);
}

void Fragment::declare_output_broadcast()
{
  impl_->require_not_built("declare_output_broadcast");
  if (!impl_->hash_key_columns.empty()) {
    throw sirius::invalid_input_exception(
      "Fragment: broadcast and hash-partitioned output are mutually exclusive");
  }
  impl_->broadcast_outputs = true;
}

void Fragment::declare_output_hash_key(std::uint32_t column_index)
{
  impl_->require_not_built("declare_output_hash_key");
  if (impl_->broadcast_outputs) {
    throw sirius::invalid_input_exception(
      "Fragment: broadcast and hash-partitioned output are mutually exclusive");
  }
  impl_->hash_key_columns.push_back(static_cast<int>(column_index));
}

void Fragment::build(const std::string& substrait_plan)
{
  impl_->require_not_built("build");

  std::unique_ptr<sirius::exec::streaming_fragment> fragment;
  // The attempt owns its capture and its partial fragment: both outlive the transaction below
  // and are committed to the Fragment only after it succeeds, so a failed attempt never leaves
  // a stored capture behind and nothing captured earlier is released under conn_mutex.
  std::shared_ptr<const sirius::object_store_scope::scope_set> captured;
  // Type-name parsing, CREATE VIEW, and Substrait lowering all need an active transaction. A
  // failure rolls back the views, so a half-declared fragment leaves nothing behind.
  in_transaction(impl_->ctx.conn_mutex, *impl_->ctx.conn, [&] {
    // Captured once the transaction is held and before any binding consumes credentials.
    captured = impl_->ctx.object_store.capture();
    run_capture_pause_hook();
    sirius::exec::fragment_spec spec;
    spec.inputs      = impl_->resolve_inputs();
    spec.outputs     = impl_->outputs;
    spec.plan_source = [this, &substrait_plan, captured](duckdb::ClientContext&) {
      impl_->create_stream_views();
      return lower_substrait(*impl_->ctx.conn, substrait_plan, *captured);
    };
    // streaming_fragment rejects a partition mode on fewer than two outputs.
    if (impl_->broadcast_outputs) {
      sirius::op::partition_spec broadcast;
      broadcast.mode    = sirius::op::partition_mode::broadcast;
      spec.partitioning = std::move(broadcast);
    } else if (!impl_->hash_key_columns.empty()) {
      // key_cast_types left empty. streaming_fragment::build() fills them from output types.
      sirius::op::partition_spec hash;
      hash.mode         = sirius::op::partition_mode::hash;
      hash.key_columns  = impl_->hash_key_columns;
      spec.partitioning = std::move(hash);
    }

    fragment = std::make_unique<sirius::exec::streaming_fragment>(*impl_->ctx.conn->context,
                                                                  std::move(spec));
    fragment->build();
  });
  impl_->object_store = std::move(captured);
  impl_->fragment     = std::move(fragment);
}

std::size_t Fragment::relay_from(Fragment& source,
                                 std::uint64_t source_stream_id,
                                 std::uint64_t input_stream_id,
                                 std::uint32_t sender_id)
{
  impl_->require_built("relay_from()");
  if (!source.impl_->fragment) {
    throw sirius::invalid_input_exception(
      "Fragment: relay_from() requires the source fragment to have been built");
  }
  return impl_->fragment->relay_from(
    *source.impl_->fragment, source_stream_id, input_stream_id, sender_id);
}

void Fragment::close_input(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_built("close_input()");
  impl_->fragment->close_input(stream_id, sender_id);
}

void Fragment::run()
{
  impl_->require_built("run()");
  // Scans read DuckDB MVCC state through the active transaction.
  in_transaction(impl_->ctx.conn_mutex, *impl_->ctx.conn, [&] { impl_->fragment->run(); });
}

void Fragment::result_to_arrow(std::uintptr_t out_stream_addr)
{
  impl_->require_built("result_to_arrow()");
  auto result = impl_->fragment->take_result();
  sirius::exec::export_arrow_result(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), kArrowBatchSize);
}

std::size_t Fragment::output_batch_count(std::uint64_t stream_id) const
{
  if (!impl_->fragment) { return 0; }
  return impl_->fragment->output_batch_count(stream_id);
}

std::uint64_t Fragment::output_row_count(std::uint64_t stream_id) const
{
  impl_->require_built("output_row_count()");
  return impl_->fragment->output_row_count(stream_id);
}

std::unique_ptr<std::vector<std::string>> Fragment::output_types() const
{
  impl_->require_built("output_types()");
  if (impl_->fragment->is_result()) {
    throw sirius::invalid_input_exception(
      "Fragment: output_types() is only valid on an intermediate fragment with output streams");
  }
  auto types = std::make_unique<std::vector<std::string>>();
  types->reserve(impl_->fragment->sink_types().size());
  for (const auto& type : impl_->fragment->sink_types()) {
    types->push_back(type.to_string());
  }
  return types;
}

std::unique_ptr<Fragment> make_fragment(Context& context)
{
  return std::unique_ptr<Fragment>(new Fragment(std::make_unique<Fragment::Impl>(*context.impl_)));
}

std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id)
{
  return std::make_unique<std::string>(stream_view_name_of(stream_id));
}

namespace testing {

void set_capture_pause_hook(std::function<void()> hook)
{
  std::shared_ptr<const std::function<void()>> replacement;
  if (hook) { replacement = std::make_shared<const std::function<void()>>(std::move(hook)); }
  {
    std::lock_guard lock(capture_pause_mutex);
    capture_pause_hook.swap(replacement);
  }
  // `replacement` now owns the retired callable and releases it here, after the lock.
}

void set_transaction_entry_hook(std::function<void()> hook)
{
  auto next = hook ? std::make_shared<const std::function<void()>>(std::move(hook)) : nullptr;
  std::shared_ptr<const std::function<void()>> retired;
  {
    std::lock_guard lock(transaction_entry_mutex);
    retired = std::exchange(transaction_entry_hook, std::move(next));
  }
}

}  // namespace testing

}  // namespace sirius::ffi
