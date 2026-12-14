/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "collation/general_ci.hpp"
#include "collation/general_ci_gpu.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace sirius::collation;

namespace {

std::string fold(std::string const& s)
{
  auto t = general_ci_host_table();
  auto const* in = reinterpret_cast<uint8_t const*>(s.data());
  std::string out(general_ci_fold(t, in, s.size(), nullptr), '\0');
  general_ci_fold(t, in, s.size(), reinterpret_cast<uint8_t*>(out.data()));
  return out;
}

std::string sort_key(std::string const& s)
{
  auto t = general_ci_host_table();
  auto const* in = reinterpret_cast<uint8_t const*>(s.data());
  std::string out(general_ci_sort_key(t, in, s.size(), nullptr), '\0');
  general_ci_sort_key(t, in, s.size(), reinterpret_cast<uint8_t*>(out.data()));
  return out;
}

// MatrixOne collation.CompareGeneralCI, written as the reference: trim trailing
// spaces, compare weights, then compare the longer tail against the space weight.
int compare_general_ci(std::string a, std::string b)
{
  auto t    = general_ci_host_table();
  auto trim = [](std::string& s) {
    while (!s.empty() && s.back() == ' ')
      s.pop_back();
  };
  trim(a);
  trim(b);
  auto const* pa = reinterpret_cast<uint8_t const*>(a.data());
  auto const* pb = reinterpret_cast<uint8_t const*>(b.data());
  std::size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    int sa, sb;
    auto wa = general_ci_order_weight(t, pa + i, a.size() - i, sa);
    auto wb = general_ci_order_weight(t, pb + j, b.size() - j, sb);
    if (wa != wb) return wa < wb ? -1 : 1;
    i += sa;
    j += sb;
  }
  for (; i < a.size();) {
    int s;
    auto w = general_ci_order_weight(t, pa + i, a.size() - i, s);
    if (w != general_ci_space_weight) return w < general_ci_space_weight ? -1 : 1;
    i += s;
  }
  for (; j < b.size();) {
    int s;
    auto w = general_ci_order_weight(t, pb + j, b.size() - j, s);
    if (w != general_ci_space_weight) return w < general_ci_space_weight ? 1 : -1;
    j += s;
  }
  return 0;
}

int sign(int v) { return (v > 0) - (v < 0); }

std::vector<std::string> corpus()
{
  // Letters in both cases, a Latin-1 letter that weighs as a base letter, the
  // space, characters below the space weight, malformed and truncated bytes, a
  // surrogate and an overlong encoding (both malformed), a supplementary
  // character (U+FFFD weight) and U+FFFD itself.
  std::vector<std::string> atoms = {"a",
                                    "A",
                                    "b",
                                    "\xc3\xa9",
                                    "E",
                                    " ",
                                    "\t",
                                    std::string(1, '\0'),
                                    "\x01",
                                    "\xff",
                                    "\xc3",
                                    "\xe2\x82",
                                    "\xed\xa0\x80",
                                    "\xc0\x80",
                                    "\xf0\x9f\x98\x80",
                                    "\xef\xbf\xbd"};
  std::vector<std::string> out = {""};
  for (auto const& x : atoms)
    out.push_back(x);
  for (auto const& x : atoms)
    for (auto const& y : atoms)
      out.push_back(x + y);
  for (auto const& x : {"a", " ", "\t"})
    for (auto const& y : {"a", " ", "\t", "\xff"})
      for (auto const& z : {"a", " ", "\t", "A"})
        out.push_back(std::string(x) + y + z);
  out.push_back("ab  \t");
  out.push_back("ab   x");
  out.push_back("AB");
  out.push_back("ab   ");
  return out;
}

std::unique_ptr<cudf::column> make_strings(std::vector<std::optional<std::string>> const& rows)
{
  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();
  auto n      = static_cast<cudf::size_type>(rows.size());
  std::string chars;
  std::vector<int32_t> offsets(rows.size() + 1, 0);
  std::vector<cudf::bitmask_type> mask(cudf::bitmask_allocation_size_bytes(n) / sizeof(cudf::bitmask_type), 0);
  cudf::size_type nulls = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i]) {
      chars += *rows[i];
      mask[i / 32] |= cudf::bitmask_type{1} << (i % 32);
    } else {
      ++nulls;
    }
    offsets[i + 1] = static_cast<int32_t>(chars.size());
  }
  rmm::device_buffer chars_buf(chars.data(), chars.size(), stream, mr);
  auto offsets_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
  cudaMemcpyAsync(offsets_col->mutable_view().data<int32_t>(),
                  offsets.data(),
                  offsets.size() * sizeof(int32_t),
                  cudaMemcpyHostToDevice,
                  stream.get());
  auto mask_buf = cudf::create_null_mask(n, cudf::mask_state::UNINITIALIZED, stream, mr);
  cudaMemcpyAsync(mask_buf.data(), mask.data(), mask.size() * sizeof(cudf::bitmask_type), cudaMemcpyHostToDevice, stream.get());
  auto col = cudf::make_strings_column(n, std::move(offsets_col), std::move(chars_buf), nulls, std::move(mask_buf));
  stream.sync();
  return col;
}

std::vector<std::optional<std::string>> to_host(cudf::column_view const& col)
{
  auto stream = cudf::get_default_stream();
  cudf::strings_column_view view(col);
  auto n = static_cast<std::size_t>(col.size());
  std::vector<int64_t> offsets(n + 1);
  auto offsets_view = view.offsets();
  if (offsets_view.type().id() == cudf::type_id::INT64) {
    cudaMemcpy(offsets.data(), offsets_view.data<int64_t>(), offsets.size() * 8, cudaMemcpyDeviceToHost);
  } else {
    std::vector<int32_t> narrow(n + 1);
    cudaMemcpy(narrow.data(), offsets_view.data<int32_t>(), narrow.size() * 4, cudaMemcpyDeviceToHost);
    std::copy(narrow.begin(), narrow.end(), offsets.begin());
  }
  std::string chars(static_cast<std::size_t>(offsets[n]), '\0');
  cudaMemcpy(chars.data(), view.chars_begin(stream), chars.size(), cudaMemcpyDeviceToHost);
  std::vector<cudf::bitmask_type> mask(cudf::num_bitmask_words(col.size()), ~cudf::bitmask_type{0});
  if (col.nullable())
    cudaMemcpy(mask.data(), col.null_mask(), mask.size() * sizeof(cudf::bitmask_type), cudaMemcpyDeviceToHost);
  std::vector<std::optional<std::string>> rows;
  for (std::size_t i = 0; i < n; ++i) {
    if (!(mask[i / 32] >> (i % 32) & 1)) {
      rows.emplace_back();
      continue;
    }
    rows.emplace_back(chars.substr(offsets[i], offsets[i + 1] - offsets[i]));
  }
  return rows;
}

}  // namespace

TEST_CASE("general_ci - weight table matches MatrixOne's digest", "[general_ci]")
{
  auto t         = general_ci_host_table();
  uint64_t state = 0xcbf29ce484222325ull;
  for (uint32_t r = 0; r <= 0xFFFF; ++r) {
    auto w = general_ci_rune_weight(t, r);
    for (uint8_t byte : {static_cast<uint8_t>(w), static_cast<uint8_t>(w >> 8)}) {
      state ^= byte;
      state *= 0x100000001b3ull;
    }
  }
  CHECK(state == general_ci_weight_digest);
}

TEST_CASE("general_ci - decoding follows Go's utf8.DecodeRune", "[general_ci]")
{
  auto decode = [](std::string const& s) {
    uint32_t rune;
    bool malformed;
    auto size = general_ci_decode(reinterpret_cast<uint8_t const*>(s.data()), s.size(), rune, malformed);
    return std::pair{malformed ? -1 : static_cast<int>(rune), size};
  };
  CHECK(decode("A") == std::pair{0x41, 1});
  CHECK(decode("\xc3\xa9") == std::pair{0xE9, 2});
  CHECK(decode("\xef\xbf\xbd") == std::pair{0xFFFD, 3});
  CHECK(decode("\xf4\x8f\xbf\xbf") == std::pair{0x10FFFF, 4});
  for (std::string bad : {"\x80", "\xc0\x80", "\xc1\xbf", "\xe0\x80\x80", "\xed\xa0\x80", "\xf0\x80\x80\x80",
                          "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xe2\x82", "\xc3"})
    CHECK(decode(bad) == std::pair{-1, 1});
}

TEST_CASE("general_ci - fold weighs each character", "[general_ci]")
{
  CHECK(fold("abc") == "ABC");
  CHECK(fold("\xc3\xa9t\xc3\xa9") == "ETE");  // é weighs as E
  CHECK(fold("a b%_\\") == "A B%_\\");
  CHECK(fold("\xff") == "\xf0\x90\x80\x80");             // malformed byte -> U+10000
  CHECK(fold("\xe2\x82") == "\xf0\x90\x80\x80\xf0\x90\x80\x80");
  CHECK(fold("\xf0\x9f\x98\x80") == "\xef\xbf\xbd");     // supplementary -> U+FFFD
  CHECK(fold("") == "");
}

TEST_CASE("general_ci - sort key order is CompareGeneralCI", "[general_ci]")
{
  auto values = corpus();
  for (auto const& a : values) {
    auto ka = sort_key(a);
    for (auto const& b : values) {
      auto kb = sort_key(b);
      CAPTURE(a, b, ka, kb);
      REQUIRE(sign(ka.compare(kb)) == compare_general_ci(a, b));
    }
  }
  CHECK(sort_key("ab   ") == sort_key("AB"));
  CHECK(sort_key("") == std::string(1, general_ci_key_end));
}

TEST_CASE("general_ci - GPU columns match the host functions", "[general_ci]")
{
  std::vector<std::optional<std::string>> rows;
  for (auto const& v : corpus())
    rows.emplace_back(v);
  rows.insert(rows.begin() + 3, std::nullopt);
  rows.emplace_back(std::nullopt);
  auto input  = make_strings(rows);
  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();
  auto folded = to_host(general_ci_fold(cudf::strings_column_view(input->view()), stream, mr)->view());
  auto keys   = to_host(general_ci_sort_key(cudf::strings_column_view(input->view()), stream, mr)->view());
  REQUIRE(folded.size() == rows.size());
  REQUIRE(keys.size() == rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    CAPTURE(i);
    if (!rows[i]) {
      CHECK_FALSE(folded[i]);
      CHECK_FALSE(keys[i]);
      continue;
    }
    REQUIRE(folded[i]);
    REQUIRE(keys[i]);
    CHECK(*folded[i] == fold(*rows[i]));
    CHECK(*keys[i] == sort_key(*rows[i]));
  }
  auto empty = make_strings({});
  CHECK(general_ci_sort_key(cudf::strings_column_view(empty->view()), stream, mr)->size() == 0);
}
