# AutoTilePolicy Output Threshold Migration

`AutoTilePolicy::memory_budget_bytes` was renamed to `max_output_bytes`, and
`AutoTilePolicyError::ZeroMemoryBudget` was renamed to `ZeroOutputLimit`.

The policy compares only the packed byte size of the selected output texture. It does not estimate
peak live graph resources, staging allocations, temporal history, or physical GPU memory. Update
field reads and error matches to the new names; the positional `AutoTilePolicy::new` call shape is
unchanged. Schedule selection and tile dispatch behavior are unchanged.
