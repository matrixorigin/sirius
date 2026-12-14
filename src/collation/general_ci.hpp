/* Copyright 2026 Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

// MatrixOne utf8mb4_general_ci text functions (SIRIUS_CAP_MO_GENERAL_CI).
//
// MatrixOne orders utf8mb4_general_ci text by collation weights and matches it
// with LIKE on folded weights; cuDF and DuckDB compare bytes. MatrixOne sends
// these two functions so the embedded engine computes the same results:
//
//   mo_general_ci_fold(s)     the UTF-8 encoding of each character's weight,
//                             with every malformed byte weighed as U+10000.
//                             Equal to MatrixOne collation.AppendGeneralCIFold;
//                             LIKE on folded text is MatrixOne's general_ci LIKE.
//   mo_general_ci_sort_key(s) bytes whose memcmp order is MatrixOne
//                             collation.CompareGeneralCI (PAD SPACE): equal
//                             keys exactly for values that compare equal.
//
// Both return NULL for NULL. The code is shared by the host (DuckDB CPU path,
// tests) and the device kernels.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define SIRIUS_GENERAL_CI_HD __host__ __device__
#else
#define SIRIUS_GENERAL_CI_HD
#endif

namespace sirius::collation {

inline constexpr char const* general_ci_fold_name     = "mo_general_ci_fold";
inline constexpr char const* general_ci_sort_key_name = "mo_general_ci_sort_key";

// FNV-1a 64 over the little-endian 16-bit weight of every code point
// U+0000..U+FFFF. MatrixOne pins the same value for its table, so a change on
// either side fails a test instead of silently changing results.
inline constexpr uint64_t general_ci_weight_digest = 0xc90d325e6df41768ull;

inline constexpr int general_ci_plane_count = 11;
// Planes whose weights differ from their code points, in table row order.
inline constexpr uint8_t general_ci_plane_ids[general_ci_plane_count] = {
  0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x1E, 0x1F, 0x21, 0x24, 0xFF};

inline constexpr uint32_t general_ci_space_weight     = 0x20;
inline constexpr uint32_t general_ci_malformed_fold   = 0x10000;  // LikeMalformedByteWeight
inline constexpr uint32_t general_ci_malformed_order  = 0x10000;  // + the byte, in sort order
inline constexpr uint32_t general_ci_supplementary    = 0xFFFD;   // weight of U+10000 and above
inline constexpr uint8_t general_ci_key_control       = 0x01;     // a weight below space follows
inline constexpr uint8_t general_ci_key_space_before_lower  = 0x02;
inline constexpr uint8_t general_ci_key_end                 = 0x03;
inline constexpr uint8_t general_ci_key_space_before_higher = 0x04;

// The weight tables: row r of `planes` holds plane general_ci_plane_ids[r];
// `plane_row` maps a plane (code point >> 8) to its row or -1.
struct general_ci_table {
  uint16_t const* planes;
  int8_t const* plane_row;
};

// Decodes one character as Go's utf8.DecodeRune does: returns its byte length
// and sets `rune`, or returns 1 with `malformed` set for an invalid or
// truncated sequence (surrogates, overlong forms and values past U+10FFFF
// included).
SIRIUS_GENERAL_CI_HD inline int general_ci_decode(uint8_t const* s,
                                                  std::size_t n,
                                                  uint32_t& rune,
                                                  bool& malformed)
{
  malformed  = false;
  uint8_t b0 = s[0];
  if (b0 < 0x80) {
    rune = b0;
    return 1;
  }
  int size   = 0;
  uint8_t lo = 0x80, hi = 0xBF;
  if (b0 >= 0xC2 && b0 <= 0xDF) {
    size = 2;
    rune = b0 & 0x1F;
  } else if (b0 >= 0xE0 && b0 <= 0xEF) {
    size = 3;
    rune = b0 & 0x0F;
    if (b0 == 0xE0) lo = 0xA0;
    if (b0 == 0xED) hi = 0x9F;
  } else if (b0 >= 0xF0 && b0 <= 0xF4) {
    size = 4;
    rune = b0 & 0x07;
    if (b0 == 0xF0) lo = 0x90;
    if (b0 == 0xF4) hi = 0x8F;
  } else {
    malformed = true;
    return 1;
  }
  if (n < static_cast<std::size_t>(size)) {
    malformed = true;
    return 1;
  }
  for (int i = 1; i < size; ++i) {
    uint8_t b = s[i];
    if (b < (i == 1 ? lo : 0x80) || b > (i == 1 ? hi : 0xBF)) {
      malformed = true;
      return 1;
    }
    rune = (rune << 6) | (b & 0x3F);
  }
  return size;
}

SIRIUS_GENERAL_CI_HD inline uint32_t general_ci_rune_weight(general_ci_table t, uint32_t rune)
{
  if (rune > 0xFFFF) return general_ci_supplementary;
  int row = t.plane_row[rune >> 8];
  return row < 0 ? rune : t.planes[row * 256 + (rune & 0xFF)];
}

// UTF-8 encoding of a weight (at most U+100FF), in code point order. Writes
// only when `out` is non-null; returns the length either way.
SIRIUS_GENERAL_CI_HD inline int general_ci_encode(uint32_t w, uint8_t* out)
{
  if (w < 0x80) {
    if (out) out[0] = static_cast<uint8_t>(w);
    return 1;
  }
  if (w < 0x800) {
    if (out) {
      out[0] = static_cast<uint8_t>(0xC0 | (w >> 6));
      out[1] = static_cast<uint8_t>(0x80 | (w & 0x3F));
    }
    return 2;
  }
  if (w < 0x10000) {
    if (out) {
      out[0] = static_cast<uint8_t>(0xE0 | (w >> 12));
      out[1] = static_cast<uint8_t>(0x80 | ((w >> 6) & 0x3F));
      out[2] = static_cast<uint8_t>(0x80 | (w & 0x3F));
    }
    return 3;
  }
  if (out) {
    out[0] = static_cast<uint8_t>(0xF0 | (w >> 18));
    out[1] = static_cast<uint8_t>(0x80 | ((w >> 12) & 0x3F));
    out[2] = static_cast<uint8_t>(0x80 | ((w >> 6) & 0x3F));
    out[3] = static_cast<uint8_t>(0x80 | (w & 0x3F));
  }
  return 4;
}

// mo_general_ci_fold: writes when `out` is non-null; returns the length.
SIRIUS_GENERAL_CI_HD inline std::size_t general_ci_fold(general_ci_table t,
                                                        uint8_t const* s,
                                                        std::size_t n,
                                                        uint8_t* out)
{
  std::size_t written = 0;
  for (std::size_t i = 0; i < n;) {
    uint32_t rune;
    bool malformed;
    i += general_ci_decode(s + i, n - i, rune, malformed);
    auto w = malformed ? general_ci_malformed_fold : general_ci_rune_weight(t, rune);
    written += general_ci_encode(w, out ? out + written : nullptr);
  }
  return written;
}

// One character's order weight, as MatrixOne collation.NextGeneralCIWeight.
SIRIUS_GENERAL_CI_HD inline uint32_t general_ci_order_weight(general_ci_table t,
                                                             uint8_t const* s,
                                                             std::size_t n,
                                                             int& size)
{
  uint32_t rune;
  bool malformed;
  size = general_ci_decode(s, n, rune, malformed);
  return malformed ? general_ci_malformed_order + s[0] : general_ci_rune_weight(t, rune);
}

// mo_general_ci_sort_key: writes when `out` is non-null; returns the length.
//
// CompareGeneralCI drops trailing spaces and then compares weight sequences as
// if both were padded with the space weight. The key encodes each weight above
// space as its UTF-8 bytes (>= 0x21, in weight order), each weight below space
// as 0x01 and the weight, and the end as 0x03. A space is compared with
// whatever the other value has at that position, which padding makes depend on
// the first non-space weight after the space run, so each space is encoded as
// 0x02 when that weight is below space and 0x04 when it is above. A trailing
// run of space weights equals the padding and is left out. Then
//   below-space < space-before-lower < end < space-before-higher < above-space
// is exactly how each of those positions compares under padding.
SIRIUS_GENERAL_CI_HD inline std::size_t general_ci_sort_key(general_ci_table t,
                                                            uint8_t const* s,
                                                            std::size_t n,
                                                            uint8_t* out)
{
  while (n > 0 && s[n - 1] == ' ')
    --n;
  std::size_t written = 0;
  auto put            = [&](uint8_t b) {
    if (out) out[written] = b;
    ++written;
  };
  for (std::size_t i = 0; i < n;) {
    int size;
    auto w = general_ci_order_weight(t, s + i, n - i, size);
    if (w == general_ci_space_weight) {
      // Find the first weight after this run of space weights.
      std::size_t j   = i + size;
      uint32_t next   = general_ci_space_weight;
      std::size_t run = 1;
      while (j < n) {
        int next_size;
        next = general_ci_order_weight(t, s + j, n - j, next_size);
        if (next != general_ci_space_weight) break;
        ++run;
        j += next_size;
      }
      if (next == general_ci_space_weight) break;  // trailing: equals the padding
      auto tag = next < general_ci_space_weight ? general_ci_key_space_before_lower
                                                : general_ci_key_space_before_higher;
      for (std::size_t k = 0; k < run; ++k)
        put(tag);
      i = j;
      continue;
    }
    if (w < general_ci_space_weight) {
      put(general_ci_key_control);
      put(static_cast<uint8_t>(w));
    } else {
      written += general_ci_encode(w, out ? out + written : nullptr);
    }
    i += size;
  }
  put(general_ci_key_end);
  return written;
}

// The host copy of the tables (the device copy lives in general_ci.cu).
general_ci_table general_ci_host_table();

}  // namespace sirius::collation
