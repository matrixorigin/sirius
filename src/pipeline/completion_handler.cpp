// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "pipeline/completion_handler.hpp"

#include "embedding/execution_stats.hpp"

namespace sirius::pipeline {
void completion_handler::gpu_task_started() const noexcept
{
  if (execution_stats_) execution_stats_->gpu_task_started();
}
void completion_handler::gpu_task_completed() const noexcept
{
  if (execution_stats_) execution_stats_->gpu_task_completed();
}
void completion_handler::tae_gpu_admission_waited() const noexcept
{
  if (execution_stats_) execution_stats_->tae_gpu_admission_wait();
}
void completion_handler::tae_gpu_reservation_admitted(std::size_t bytes) const noexcept
{
  if (execution_stats_) execution_stats_->tae_gpu_reservation(bytes);
}
}  // namespace sirius::pipeline
