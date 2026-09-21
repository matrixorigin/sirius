// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "config/block.hpp"
#include "config/option.hpp"
#include "config/size.hpp"
#include "config/validators.hpp"
#include "sirius_config.hpp"

namespace sirius::config {

struct embedding_options : block_base<embedding_options> {
  config_option<ubytes> metadata_capacity_bytes =
    option<ubytes>("metadata_capacity_bytes")
      .validate(positive<ubytes>{})
      .fallback(ubytes(embedding_config{}.metadata_capacity_bytes))
      .describe("metadata capacity for an embedded query")
      .build();
  config_option<ubytes> tae_host_staging_bytes =
    option<ubytes>("tae_host_staging_bytes")
      .validate(positive<ubytes>{})
      .fallback(ubytes(embedding_config{}.tae_host_staging_bytes))
      .describe("host staging capacity for embedded TAE reads")
      .build();

  auto fields() { return field_list(metadata_capacity_bytes, tae_host_staging_bytes); }
};

}  // namespace sirius::config
