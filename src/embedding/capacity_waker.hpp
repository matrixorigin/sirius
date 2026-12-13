/* Copyright 2026 Sirius Contributors.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace sirius::embedding {
// Scheduler notifications must be nonblocking and must not borrow raw operators.
// Implementations hold a weak query owner so old leases cannot wake a new query.
struct capacity_waker {
  virtual ~capacity_waker()    = default;
  virtual void wake() noexcept = 0;
};
}  // namespace sirius::embedding
