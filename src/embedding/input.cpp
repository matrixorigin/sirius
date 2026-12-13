/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "embedding/input.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <utility>

namespace sirius::embedding {
static_assert(std::endian::native == std::endian::little);
namespace {
void require(bool value, const char* message)
{
  if (!value) throw failure(SIRIUS_INVALID_ARGUMENT, message);
}
void range(std::size_t offset, std::size_t size, std::size_t capacity)
{
  require(offset <= capacity && size <= capacity - offset, "native input range outside lease");
}
template <class T>
T load(input_storage const& data, std::size_t offset)
{
  T value{};
  data.read(offset, {reinterpret_cast<std::byte*>(&value), sizeof(value)});
  return value;
}
template <class T>
T load(const std::byte* p)
{
  T value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}
// Calls fn(record, index) for each of count consecutive Size-byte records at
// offset. A record split across storage blocks is assembled in a carry buffer.
template <std::size_t Size, class F>
void for_each_record(input_storage const& data, std::size_t offset, std::size_t count, F&& fn)
{
  std::array<std::byte, Size> carry;
  std::size_t held = 0, index = 0;
  data.scan(offset, count * Size, [&](std::span<const std::byte> chunk) {
    if (held) {
      auto take = std::min(Size - held, chunk.size());
      std::memcpy(carry.data() + held, chunk.data(), take);
      held += take;
      chunk = chunk.subspan(take);
      if (held < Size) return;
      fn(carry.data(), index++);
      held = 0;
    }
    auto whole = chunk.size() / Size;
    for (std::size_t i = 0; i < whole; ++i)
      fn(chunk.data() + i * Size, index++);
    chunk = chunk.subspan(whole * Size);
    if (!chunk.empty()) {
      std::memcpy(carry.data(), chunk.data(), chunk.size());
      held = chunk.size();
    }
  });
}
}  // namespace
void input_storage::scan(std::size_t offset,
                         std::size_t bytes,
                         std::function<void(std::span<const std::byte>)> const& fn) const
{
  range(offset, bytes, size());
  // On the heap: producers may publish from threads with small stacks.
  std::vector<std::byte> buffer(std::min<std::size_t>(bytes, 64u << 10));
  while (bytes) {
    auto count = std::min(bytes, buffer.size());
    read(offset, {buffer.data(), count});
    fn({buffer.data(), count});
    offset += count;
    bytes -= count;
  }
}
void input_storage::initialize(std::size_t bytes)
{
  range(0, bytes, size());
  visit([bytes](std::size_t offset, std::span<std::byte> block) {
    if (offset < bytes) std::memset(block.data(), 0, std::min(block.size(), bytes - offset));
  });
}
void input_storage::write(std::size_t offset, std::span<const std::byte> bytes)
{
  range(offset, bytes.size(), size());
  auto const end = offset + bytes.size();
  visit([&](std::size_t start, std::span<std::byte> block) {
    auto lo = std::max(start, offset), hi = std::min(start + block.size(), end);
    if (lo < hi) std::memcpy(block.data() + lo - start, bytes.data() + lo - offset, hi - lo);
  });
}
void input_storage::read(std::size_t offset, std::span<std::byte> bytes) const
{
  range(offset, bytes.size(), size());
  auto const end = offset + bytes.size();
  const_cast<input_storage*>(this)->visit([&](std::size_t start, std::span<std::byte> block) {
    auto lo = std::max(start, offset), hi = std::min(start + block.size(), end);
    if (lo < hi) std::memcpy(bytes.data() + lo - offset, block.data() + lo - start, hi - lo);
  });
}
bool input_string_type(uint32_t oid) { return oid == 60 || oid == 61 || oid == 70 || oid == 71; }
std::size_t input_element_size(uint32_t oid)
{
  switch (oid) {
    case 10:
    case 20:
    case 25: return 1;
    case 21:
    case 26: return 2;
    case 22:
    case 27:
    case 30:
    case 50: return 4;
    case 23:
    case 28:
    case 31:
    case 32:
    case 52: return 8;
    case 33: return 16;
    case 34: return 32;
    default:
      if (input_string_type(oid)) return 24;
  }
  throw failure(SIRIUS_UNSUPPORTED, "unsupported native MO column type");
}
void validate_input_schema(std::span<const sirius_input_column> columns)
{
  require(columns.size() <= input_columns_limit, "too many native input columns");
  for (auto const& c : columns) {
    (void)input_element_size(c.oid);
    require(c.nullable <= 1, "invalid native column nullability");
    if (c.oid == 32 || c.oid == 33 || c.oid == 34)
      require(c.width >= 1 &&
                c.width <= (c.oid == 32   ? 18
                            : c.oid == 33 ? 38
                                          : 76) &&
                c.scale >= 0 && c.scale <= c.width,
              "invalid native decimal precision or scale");
  }
}
input_batch::~input_batch()
{
  // Retire physical ownership, then the public gauge, before returned credit
  // wakes a producer that can charge the same window again.
  storage.reset();
  std::vector<sirius_input_vector>{}.swap(columns);
  std::vector<input_column_summary>{}.swap(summaries);
  if (stats) stats->mo_input_release(charged_bytes);
  credit.reset();
  if (owner && !published) owner->release_filling();
}
void input_batch::write(std::size_t offset, std::span<const std::byte> bytes)
{
  require(!published, "published input is immutable");
  range(offset, bytes.size(), payload_bytes);
  storage->write(offset, bytes);
}
bool input_batch::is_null(std::size_t column, uint32_t row) const
{
  auto const& c = columns[column];
  if (c.vector_class == SIRIUS_VECTOR_NULL) return true;
  if (c.vector_class == SIRIUS_VECTOR_CONSTANT) row = 0;
  auto byte = row / 8;
  return byte < c.null_bytes && (load<uint8_t>(*storage, c.null_offset + byte) & (1u << (row % 8)));
}
std::pair<std::size_t, std::size_t> input_batch::string_range(std::size_t column,
                                                              uint32_t row) const
{
  if (is_null(column, row)) return {0, 0};
  auto const& c = columns[column];
  if (c.vector_class == SIRIUS_VECTOR_STRING_OFFSETS) {
    // Publication proved the offsets monotonic and bounded by the area.
    auto at    = c.data_offset + static_cast<std::size_t>(row) * 4;
    auto first = load<uint32_t>(*storage, at);
    return {c.area_offset + first, load<uint32_t>(*storage, at + 4) - first};
  }
  if (c.vector_class == SIRIUS_VECTOR_DICT) {
    // Publication proved every non-NULL code names a bounded entry.
    auto code  = load<uint8_t>(*storage, c.data_offset + row);
    auto at    = c.area_offset + static_cast<std::size_t>(code) * 4;
    auto first = load<uint32_t>(*storage, at);
    return {c.area_offset + first, load<uint32_t>(*storage, at + 4) - first};
  }
  if (c.vector_class == SIRIUS_VECTOR_CONSTANT) row = 0;
  auto start  = c.data_offset + static_cast<std::size_t>(row) * 24;
  auto length = load<uint8_t>(*storage, start);
  if (length <= 23) return {start + 1, length};
  require(load<uint32_t>(*storage, start) == UINT32_MAX, "invalid native varlena tag");
  auto offset = load<uint32_t>(*storage, start + 4);
  auto size   = load<uint32_t>(*storage, start + 8);
  range(offset, size, c.area_bytes);
  return {c.area_offset + offset, size};
}
native_input::native_input(uint64_t binding,
                           std::vector<sirius_input_column> columns,
                           std::stop_token stop,
                           clock::time_point deadline,
                           std::size_t bytes,
                           std::size_t count,
                           std::shared_ptr<execution_stats> stats,
                           std::size_t target_bytes)
  : schema(std::move(columns)),
    id(binding),
    capacity(bytes),
    stop_(stop),
    deadline_(deadline),
    stats_(std::move(stats)),
    target_(target_bytes),
    budget_(bytes, count),
    cancel_(stop, [this] { this->stop(); })
{
  validate_input_schema(schema);
  require(bytes <= input_window && count <= 128, "native input limits exceed hard bounds");
  require(target_ > schema.size() * 68 && target_ <= input_target,
          "native input target exceeds bounded planning limits");
}
void native_input::activate(std::shared_ptr<input_pool> pool)
{
  std::lock_guard lock(mutex_);
  check_open();
  require(pool && !pool_, "native input activation must occur once");
  pool_ = std::move(pool);
}
void native_input::check_open() const
{
  if (error_.code) throw failure(error_.code, error_.message);
  if (stop_.stop_requested()) throw failure(SIRIUS_CANCELLED, "native query cancelled");
  if (clock::now() >= deadline_) throw failure(SIRIUS_TIMEOUT, "native query deadline expired");
  if (eos_) throw failure(SIRIUS_INVALID_STATE, "native input already finished");
}
std::shared_ptr<input_batch> native_input::acquire(std::size_t bytes, clock::time_point until)
{
  std::shared_ptr<input_pool> pool;
  {
    std::lock_guard lock(mutex_);
    check_open();
    if (!pool_) throw failure(SIRIUS_INVALID_STATE, "native input is not activated");
    pool = pool_;
  }
  require(bytes > 0 && bytes <= capacity, "native input lease size outside window");
  auto allocated = pool->rounded(bytes);
  require(allocated >= bytes, "native pool rounding truncates input lease");
  if (allocated > capacity)
    throw failure(SIRIUS_RESOURCE_EXHAUSTED, "native pool rounding exceeds input window");
  // Charge retained descriptors as well as physical pool blocks, before either
  // allocation. Constant/NULL vectors cannot hide metadata outside the window.
  auto charged =
    allocated + schema.size() * (sizeof(sirius_input_vector) + sizeof(input_column_summary));
  buffer_budget::lease credit;
  auto status = budget_.acquire(charged, stop_, clock::now(), credit);
  struct waiter_registration {
    native_input* owner{nullptr};
    void reset() noexcept
    {
      if (!owner) return;
      std::lock_guard lock(owner->mutex_);
      --owner->capacity_waiters_;
      owner = nullptr;
    }
    ~waiter_registration() { reset(); }
  } waiter;
  if (status == SIRIUS_TIMEOUT) {
    const bool wait = until > clock::now();
    {
      std::lock_guard lock(mutex_);
      check_open();
      // Durable even for a zero-wait acquire: the consumer must be able to
      // flush before a producer can retry, allocate, or publish another frame.
      pressure_ = true;
      if (wait) {
        ++capacity_waiters_;
        waiter.owner = this;
        ++blocked_;
        if (stats_) stats_->mo_input_blocked();
      }
    }
    notify();
    if (wait) status = budget_.acquire(charged, stop_, std::min(until, deadline_), credit);
  }
  waiter.reset();
  if (status != SIRIUS_OK) {
    std::lock_guard lock(mutex_);
    check_open();
    throw failure(status, "native input capacity unavailable");
  }
  {
    std::lock_guard lock(mutex_);
    check_open();
    pressure_ = false;  // other active waiters independently keep flushing
  }
  auto batch           = std::make_shared<input_batch>();
  batch->stats         = stats_;
  batch->charged_bytes = charged;
  if (batch->stats) batch->stats->mo_input_retain(charged);
  batch->credit        = std::move(credit);
  batch->pool          = pool;
  batch->storage       = pool->allocate(allocated);
  batch->payload_bytes = bytes;
  require(batch->storage && batch->storage->size() == allocated, "invalid native pool allocation");
  // Initialize every addressable byte, including fields a caller leaves
  // unwritten. Physical pool padding stays charged but is never exposed or
  // uploaded, so clearing it would amplify work for selective reader batches.
  batch->storage->initialize(bytes);
  {
    std::lock_guard lock(mutex_);
    check_open();
    ++filling_;
    batch->owner = shared_from_this();
  }
  return batch;
}
void native_input::publish(std::shared_ptr<input_batch> const& batch,
                           uint32_t rows,
                           std::span<const sirius_input_vector> columns)
{
  require(batch && batch->owner.get() == this && !batch->published, "wrong native input lease");
  require(rows <= INT32_MAX && columns.size() == schema.size(), "native input schema/row mismatch");
  // Caller has exclusive ownership of an unpublished batch. Validation and
  // potentially large scans never hold the queue or coordinator mutex.
  batch->columns.assign(columns.begin(), columns.end());
  batch->summaries.assign(columns.size(), {});
  batch->expanded_bytes = schema.empty() ? rows : 0;
  batch->rows           = rows;
  for (std::size_t k = 0; k < columns.size(); ++k) {
    auto const& c     = columns[k];
    auto const string = input_string_type(schema[k].oid);
    auto const dict   = c.vector_class == SIRIUS_VECTOR_DICT;
    auto const flat   = c.vector_class == SIRIUS_VECTOR_FLAT ||
                        c.vector_class == SIRIUS_VECTOR_STRING_OFFSETS || dict;
    require(c.reserved == 0 && c.vector_class <= SIRIUS_VECTOR_DICT, "invalid native vector class");
    require(c.vector_class != SIRIUS_VECTOR_STRING_OFFSETS || string,
            "string offsets require a string column");
    range(c.data_offset, c.data_bytes, batch->payload_bytes);
    range(c.area_offset, c.area_bytes, batch->payload_bytes);
    range(c.null_offset, c.null_bytes, batch->payload_bytes);
    auto physical_rows = flat ? rows : (rows ? 1u : 0u);
    auto const values =
      c.vector_class == SIRIUS_VECTOR_STRING_OFFSETS
        ? (static_cast<std::size_t>(physical_rows) + 1) * 4
      : dict ? static_cast<std::size_t>(physical_rows)
             : static_cast<std::size_t>(physical_rows) * input_element_size(schema[k].oid);
    require(c.vector_class == SIRIUS_VECTOR_NULL || c.data_bytes >= values,
            "truncated native column values");
    require(c.null_bytes % 8 == 0 &&
              c.null_bytes <= ((static_cast<uint64_t>(physical_rows) + 63) / 64) * 8,
            "invalid native null bitmap length");
    auto& summary = batch->summaries[k];
    if (c.vector_class == SIRIUS_VECTOR_NULL) {
      summary.nulls = physical_rows;
      require(schema[k].nullable || summary.nulls == 0, "NULL in nonnullable native column");
    } else {
      // Rows past the bitmap are valid. Bits past the last row are ignored.
      std::vector<uint64_t> words(c.null_bytes / 8);
      if (!words.empty())
        batch->storage->read(c.null_offset, std::as_writable_bytes(std::span{words}));
      for (std::size_t w = 0; w < words.size(); ++w) {
        auto bits = words[w];
        auto base = w * 64;
        if (base >= physical_rows) break;
        if (physical_rows - base < 64) bits &= (uint64_t{1} << (physical_rows - base)) - 1;
        summary.nulls += std::popcount(bits);
      }
      auto null = [&](std::size_t r) {
        return r / 64 < words.size() && ((words[r / 64] >> (r % 64)) & 1u);
      };
      // A string column is checked row by row, in the order the per-row
      // validation always used, so a batch with several faults reports the
      // first row's. Other columns have no per-row checks besides NULLs.
      auto nonnull = [&](std::size_t r) {
        require(schema[k].nullable || !null(r), "NULL in nonnullable native column");
      };
      if (!string && !dict)
        require(schema[k].nullable || summary.nulls == 0, "NULL in nonnullable native column");
      if (dict) {
        // The dictionary is checked before any row, then the rows in order.
        // Every malformed descriptor is INVALID_ARGUMENT before an entry's
        // size can exhaust resources, and only referenced entries count.
        std::vector<uint32_t> lengths;
        std::size_t entries;
        if (string) {
          require(c.area_bytes >= 4, "invalid native dictionary");
          auto first = load<uint32_t>(*batch->storage, c.area_offset);
          require(first % 4 == 0 && first >= 4 && first <= 257 * 4 && first <= c.area_bytes,
                  "invalid native dictionary");
          entries           = first / 4 - 1;
          uint32_t previous = first;
          for_each_record<4>(
            *batch->storage, c.area_offset + 4, entries, [&](const std::byte* p, std::size_t) {
              auto offset = load<uint32_t>(p);
              require(offset >= previous, "native dictionary offsets are not monotonic");
              require(offset <= c.area_bytes, "native dictionary offset outside area");
              lengths.push_back(offset - previous);
              previous = offset;
            });
        } else {
          auto size = input_element_size(schema[k].oid);
          require(c.area_bytes % size == 0 && c.area_bytes / size <= 256,
                  "invalid native dictionary");
          entries = c.area_bytes / size;
        }
        uint32_t longest = 0;
        if (summary.nulls == 0) {
          // Every row is non-NULL: count each code, then check the codes
          // used and sum their entries, without a per-row callback.
          std::array<uint64_t, 256> counts{};
          batch->storage->scan(c.data_offset, physical_rows, [&](std::span<const std::byte> chunk) {
            for (auto b : chunk)
              ++counts[std::to_integer<uint8_t>(b)];
          });
          for (std::size_t code = 0; code < counts.size(); ++code) {
            if (!counts[code]) continue;
            require(code < entries, "native dictionary code out of range");
            if (!string) continue;
            summary.chars += counts[code] * lengths[code];
            longest = std::max(longest, lengths[code]);
          }
        } else {
          for_each_record<1>(
            *batch->storage, c.data_offset, physical_rows, [&](const std::byte* p, std::size_t r) {
              nonnull(r);
              if (null(r)) return;
              auto code = load<uint8_t>(p);
              require(code < entries, "native dictionary code out of range");
              if (!string) return;
              summary.chars += lengths[code];
              longest = std::max(longest, lengths[code]);
            });
        }
        if (longest > input_window - 8)
          throw failure(SIRIUS_RESOURCE_EXHAUSTED, "native row exceeds expanded limit");
      } else if (string && c.vector_class == SIRIUS_VECTOR_STRING_OFFSETS) {
        uint32_t first = 0, previous = 0;
        for_each_record<4>(
          *batch->storage,
          c.data_offset,
          static_cast<std::size_t>(physical_rows) + 1,
          [&](const std::byte* p, std::size_t r) {
            // Offset r ends row r - 1. Every malformed descriptor is
            // INVALID_ARGUMENT before a row's size can exhaust resources.
            auto offset = load<uint32_t>(p);
            if (r) nonnull(r - 1);
            require(offset >= previous, "native string offsets are not monotonic");
            require(offset <= c.area_bytes, "native string offset outside area");
            if (r == 0) {
              first = previous = offset;
              return;
            }
            require(offset == previous || !null(r - 1), "NULL native string row is not empty");
            if (offset - previous > input_window - 8)
              throw failure(SIRIUS_RESOURCE_EXHAUSTED, "native row exceeds expanded limit");
            previous = offset;
          });
        summary.chars = previous - first;
      } else if (string) {
        for_each_record<24>(
          *batch->storage, c.data_offset, physical_rows, [&](const std::byte* p, std::size_t r) {
            nonnull(r);
            if (null(r)) return;
            auto length = load<uint8_t>(p);
            if (length <= 23) {
              summary.chars += length;
              return;
            }
            require(load<uint32_t>(p) == UINT32_MAX, "invalid native varlena tag");
            auto offset = load<uint32_t>(p + 4), size = load<uint32_t>(p + 8);
            range(offset, size, c.area_bytes);
            if (size > input_window - 8)
              throw failure(SIRIUS_RESOURCE_EXHAUSTED, "native row exceeds expanded limit");
            summary.chars += size;
          });
      }
    }
    if (!flat) {
      batch->summaries[k].chars *= rows;
      batch->summaries[k].nulls *= rows;
    }
    batch->expanded_bytes +=
      static_cast<unsigned __int128>(rows) *
        (input_string_type(schema[k].oid) ? 5 : 1 + input_element_size(schema[k].oid)) +
      batch->summaries[k].chars;
  }
  {
    std::lock_guard lock(mutex_);
    check_open();
    if (rows) queue_.push_back(batch);  // allocation failure preserves filling ownership
    had_rows_        = had_rows_ || rows != 0;
    batch->published = true;
    --filling_;
  }
  notify();
}
void native_input::finish()
{
  {
    std::lock_guard lock(mutex_);
    if (eos_ && !error_.code) return;
    check_open();
    if (filling_) throw failure(SIRIUS_BUSY, "publish or release filling batches before EOS");
    eos_ = true;
  }
  budget_.close();
  notify();
}
void native_input::stop(sirius_status code, const char* message)
{
  {
    std::lock_guard lock(mutex_);
    if (!error_.code) assign_error(error_, code, message);
  }
  budget_.close();
  notify();
}
void native_input::discard()
{
  std::deque<std::shared_ptr<input_batch>> dropped;
  std::shared_ptr<input_pool> pool;
  {
    std::lock_guard lock(mutex_);
    dropped.swap(queue_);
    front_row_             = 0;
    front_remaining_bytes_ = 0;
    pressure_              = false;
    pool                   = std::move(pool_);
  }
  dropped.clear();
}
void native_input::subscribe(std::shared_ptr<capacity_waker> wake)
{
  {
    std::lock_guard lock(mutex_);
    waker_ = wake;
  }
  expanded_.set_waker(std::move(wake));
  notify();  // covers publication before subscription
}
void native_input::notify() const
{
  std::shared_ptr<capacity_waker> wake;
  {
    std::lock_guard lock(mutex_);
    wake = waker_;
  }
  if (wake) wake->wake();
}
bool native_input::ready() const
{
  std::lock_guard lock(mutex_);
  return ready_locked();
}
bool native_input::ready_locked() const
{
  if (error_.code || (eos_ && queue_.empty())) return true;
  if (queue_.empty()) return false;
  unsigned __int128 bytes = schema.size() * 68;
  uint64_t rows           = 0;
  for (std::size_t i = 0; i < queue_.size(); ++i) {
    bytes += i == 0 && front_row_ ? front_remaining_bytes_ : queue_[i]->expanded_bytes;
    rows += queue_[i]->rows - (i == 0 ? front_row_ : 0);
    if (bytes >= target_ || rows >= INT32_MAX) break;
  }
  if (!eos_ && queue_.size() < 128 && bytes < target_ && rows < INT32_MAX) {
    if (!pressure_ && !capacity_waiters_) return false;
    // Pressure means a full window. A unit already in flight returns window
    // credit when it completes and wakes this input, so keep coalescing:
    // with several producers some are always waiting, and flushing on every
    // publication would turn each one into its own tiny GPU unit.
    if (expanded_.inspect().leases) return false;
  }
  auto credit = expanded_.inspect();
  auto needed = static_cast<std::size_t>(std::min<unsigned __int128>(bytes, target_));
  return credit.leases < 128 && needed <= input_window - credit.bytes;
}
bool native_input::exhausted() const
{
  std::lock_guard lock(mutex_);
  return !error_.code && eos_ && queue_.empty() && (had_rows_ || empty_claimed_);
}
bool native_input::finished() const
{
  std::lock_guard lock(mutex_);
  return eos_;
}
sirius_error native_input::outcome() const
{
  std::lock_guard lock(mutex_);
  return error_;
}
void native_input::release_filling()
{
  std::lock_guard lock(mutex_);
  --filling_;
}
sirius_input_stats native_input::inspect() const
{
  std::lock_guard lock(mutex_);
  auto b = budget_.inspect();
  return {sizeof(sirius_input_stats),
          SIRIUS_ABI_VERSION,
          b.bytes,
          b.peak,
          b.leases,
          queue_.size(),
          filling_,
          blocked_.load(),
          expanded_.inspect().leases};
}
std::unique_ptr<input_unit> native_input::claim()
{
  std::unique_lock serial(claim_mutex_, std::try_to_lock);
  if (!serial.owns_lock()) return nullptr;
  std::vector<std::shared_ptr<input_batch>> pending;
  uint32_t front                = 0;
  unsigned __int128 front_bytes = 0;
  {
    std::lock_guard lock(mutex_);
    if (error_.code) {
      if (error_.code == SIRIUS_NOT_NEEDED) return nullptr;
      throw failure(error_.code, error_.message);
    }
    if (queue_.empty()) {
      if (!eos_ || had_rows_ || empty_claimed_) return nullptr;
      auto empty = std::make_unique<input_unit>();
      empty->chars.resize(schema.size());
      empty->nulls.resize(schema.size());
      empty_claimed_ = true;
      if (stats_) stats_->mo_input_unit();
      return empty;
    }
    if (!ready_locked()) return nullptr;
    pending.assign(queue_.begin(), queue_.end());
    front       = front_row_;
    front_bytes = front_remaining_bytes_;
  }
  auto unit = std::make_unique<input_unit>();
  unit->chars.resize(schema.size());
  unit->nulls.resize(schema.size());
  unit->slices.reserve(128);
  // Select a unit independently of free credit. A shortage parks the complete
  // plan instead of turning the last few available bytes into a tiny GPU task.
  auto limit = target_;
  // Bound per-column validity padding and string offset sentinels as well as
  // row-dependent data. GPU reservations additionally include upload/scratch.
  unit->bytes                 = schema.size() * 68;
  unsigned __int128 remaining = 0;
  // First plan without mutating the queue; allocation/credit failures cannot
  // lose rows. Bounded descriptor fan-in, no eager list of all source units.
  for (auto const& batch : pending) {
    uint32_t begin = unit->slices.empty() ? front : 0;
    uint32_t end   = begin;
    remaining      = begin ? front_bytes : batch->expanded_bytes;
    auto terminal  = outcome();
    if (terminal.code == SIRIUS_NOT_NEEDED) return nullptr;
    if (terminal.code) throw failure(terminal.code, terminal.message);
    if (stop_.stop_requested()) throw failure(SIRIUS_CANCELLED, "native query cancelled");
    if (clock::now() >= deadline_) throw failure(SIRIUS_TIMEOUT, "native query deadline expired");
    // Publication already inspected these immutable bytes. Whole-frame
    // coalescing adds summaries rather than rescanning every source row.
    if (!begin && remaining <= limit - std::min(limit, unit->bytes) &&
        batch->rows <= INT32_MAX - unit->rows) {
      for (std::size_t k = 0; k < schema.size(); ++k) {
        unit->chars[k] += batch->summaries[k].chars;
        unit->nulls[k] += batch->summaries[k].nulls;
      }
      unit->bytes += static_cast<std::size_t>(remaining);
      unit->rows += batch->rows;
      remaining = 0;
      end       = batch->rows;
    }
    for (; end < batch->rows; ++end) {
      if ((end & 4095u) == 0) {
        auto terminal = outcome();
        if (terminal.code == SIRIUS_NOT_NEEDED) return nullptr;
        if (terminal.code) throw failure(terminal.code, terminal.message);
        if (stop_.stop_requested()) throw failure(SIRIUS_CANCELLED, "native query cancelled");
        if (clock::now() >= deadline_)
          throw failure(SIRIUS_TIMEOUT, "native query deadline expired");
      }
      std::size_t cost = schema.empty() ? 1 : 0;
      for (std::size_t k = 0; k < schema.size(); ++k)
        cost += input_string_type(schema[k].oid) ? 5 + batch->string_range(k, end).second
                                                 : 1 + input_element_size(schema[k].oid);
      if (cost > input_window - schema.size() * 68)
        throw failure(SIRIUS_RESOURCE_EXHAUSTED, "native row exceeds expanded limit");
      if (cost > input_window - unit->bytes ||
          (unit->rows && cost > limit - std::min(limit, unit->bytes)))
        break;
      for (std::size_t k = 0; k < schema.size(); ++k) {
        if (input_string_type(schema[k].oid)) unit->chars[k] += batch->string_range(k, end).second;
        unit->nulls[k] += batch->is_null(k, end);
      }
      unit->bytes += cost;
      remaining -= cost;
      ++unit->rows;
      if (unit->rows == INT32_MAX) {
        ++end;
        break;
      }
    }
    if (end > begin) unit->slices.push_back({batch, begin, end - begin});
    if (end < batch->rows || unit->slices.size() == 128 || unit->bytes >= limit ||
        unit->rows == INT32_MAX)
      break;
  }
  if (unit->slices.empty()) return nullptr;
  if (expanded_.try_acquire(unit->bytes, unit->expanded_credit) != SIRIUS_OK) return nullptr;
  {
    std::lock_guard lock(mutex_);
    if (error_.code == SIRIUS_NOT_NEEDED) return nullptr;
    if (error_.code) throw failure(error_.code, error_.message);
    for (auto const& slice : unit->slices) {
      front_row_ = slice.begin + slice.rows;
      if (front_row_ == queue_.front()->rows) {
        queue_.pop_front();
        front_row_ = 0;
      }
    }
    front_remaining_bytes_ = front_row_ ? remaining : 0;
    if (queue_.empty()) pressure_ = false;
  }
  if (stats_) stats_->mo_input_unit();
  return unit;
}
void input_registry::stop()
{
  for (auto const& read : reads)
    read->stop();
}
void input_registry::discard()
{
  for (auto const& read : reads)
    read->discard();
}
sirius_error input_registry::outcome() const
{
  for (auto const& read : reads) {
    auto error = read->outcome();
    if (error.code && error.code != SIRIUS_NOT_NEEDED && error.code != SIRIUS_CANCELLED)
      return error;
  }
  return {};
}
}  // namespace sirius::embedding
