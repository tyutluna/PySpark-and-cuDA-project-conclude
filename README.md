# SQL-Style Data Manipulation on GPU — PySpark/cuDF-for-Spark, cuDF, and Polars

Practice project for filtering, selecting, joins, aggregation, sorting, and window
functions on a ~1,000,000-row dataset — implemented three ways so the same queries
can be compared across engines and across CPU vs GPU.

## Files

| File | What it is |
|---|---|
| `pyspark_rapids_sql_practice.ipynb` | PySpark + **cuDF for Apache Spark** (NVIDIA's current name for what was previously called the RAPIDS Accelerator for Apache Spark — a JVM plugin, `rapids-4-spark`, that GPU-accelerates Spark's existing DataFrame/SQL engine). |
| `cudf_sql_practice.ipynb` | Pure Python, no JVM. NVIDIA cuDF, a pandas-like GPU dataframe library. |
| `cudf_vs_polars_sql_practice.ipynb` | Same queries built twice from identical data — cuDF (GPU) side-by-side with Polars (CPU, multi-threaded) — plus a 3-way timing comparison against plain pandas. |
| `orders.parquet` / `orders.csv` | Fact table, 1,000,000 rows: order line items (customer, product, date, quantity, price, discount, status, order country). |
| `customers.parquet` / `customers.csv` | Dimension table, 50,000 rows: customer country, segment, signup date. |
| `products.parquet` / `products.csv` | Dimension table, 2,000 rows: product category, unit cost. |

Each notebook can regenerate this dataset itself, or you can upload the `.parquet`
files directly and skip the generation cells.

## Requirements

- Google Colab with a **GPU runtime** (`Runtime > Change runtime type > GPU` — the
  free T4 tier is enough for all three notebooks at this data size).
- No local setup — each notebook installs its own dependencies in the first cells.

## Dataset schema

A small star schema:

```
customers                  products                  orders (1,000,000 rows)
----------                 --------                  -----------------------
customer_id (PK)           product_id (PK)            order_id (PK)
country                    category                   customer_id (FK)
segment                    unit_cost                  product_id (FK)
signup_date                                            order_date
                                                        quantity
                                                        unit_price
                                                        discount_pct
                                                        net_amount
                                                        payment_method
                                                        status
                                                        order_country
```

One row per **order** (not per line item — every row has a unique `order_id`).
`order_country` and `customers.country` are deliberately separate columns, both
drawn from the same list of country names but representing different things
(where the order shipped vs. where the customer is based) — don't assume they
match for a given row.

### What counts as "revenue"

`status` takes one of four values: `Completed`, `Pending`, `Cancelled`, `Returned`.
Throughout all three notebooks, anything labeled **"revenue"** or **"spend"** is
computed only from `status == 'Completed'` rows — Cancelled, Returned, and Pending
orders are all excluded, since none of those have actually delivered recognized
value. Where a query intentionally includes every status (e.g. "gross order value
by status"), it's labeled as gross value, not revenue, to keep that distinction
visible rather than implicit.

## Why three versions

| | PySpark + cuDF for Spark | cuDF | Polars |
|---|---|---|---|
| Needs Java/JVM? | Yes (Spark's engine is JVM-based; the plugin is a JVM plugin) | No | No |
| Needs a GPU? | Yes | Yes | No — CPU, multi-threaded |
| SQL-string queries (`spark.sql("SELECT...")`)? | Yes | No — dataframe methods only | No — dataframe methods only |
| Scala/Spark version pinned | Scala 2.12, Spark 3.5.1 (Scala 2.13 builds support Spark 4.x, not used here) | n/a | n/a |
| Built for | Distributed clusters (scales past one machine) | Single/multi-GPU | Single/multi-core CPU |

If you only care about the GPU-acceleration concept without the Spark/JVM overhead,
`cudf_sql_practice.ipynb` is the simplest entry point. If you want to see whether
the GPU move is actually worth it versus a fast CPU baseline, use
`cudf_vs_polars_sql_practice.ipynb`.

## CPU vs GPU comparison

Each notebook's final section runs the *same* query (join → group-by → sort over
the full 1,000,000-row `orders` table) on CPU and GPU and reports a speedup ratio,
rather than asserting a number up front — actual speedup depends heavily on which
GPU Colab assigns you (T4 / L4 / A100 differ a lot) and how many CPU cores are
available on the CPU side.

The PySpark benchmark specifically:
1. **Verifies correctness before comparing speed** — runs the query under both
   `spark.rapids.sql.enabled=false` and `=true`, sorts and compares the actual
   result sets, and asserts they're identical before trusting any timing number.
   A fast wrong answer isn't a useful benchmark result.
2. **Discards a warm-up run** on each side — the first GPU query in a session pays
   a one-off CUDA context / JIT compilation cost that has nothing to do with the
   query itself.
3. **Takes the median of 5 repeated runs**, not a single measurement — a lone
   CPU-then-GPU run is confounded by the CPU side benefiting from warm file/OS
   caches simply because it ran first.

### What we verified directly

Run in a CPU-only sandbox with a single core (no GPU available in that environment)
— this confirms the Polars pipeline is correct and gives a real CPU reference
point, though a single core understates what Polars does on Colab's multi-core CPU:

| Operation | Polars time (1 CPU core) |
|---|---|
| Dataset generation (1M orders + dimensions) | 1.82s |
| Filter + select | 0.03s |
| Join (orders → customers → products) | 1.15s |
| Group-by aggregation | 0.04s |
| Sort | 0.20s |
| Window: rank within group | 0.54s |
| Window: running total (`cum_sum` + `over`) | 0.12s |
| Window: lag (`shift` + `over`) | 0.17s |
| Full pipeline (join + group-by + sort) | 0.69s |

We deliberately did **not** fabricate GPU numbers — none of the three notebooks
were run end-to-end against an actual GPU while building this repo. Run each
notebook's final section yourself and record the real numbers your Colab session
produces.

### What to expect, and why

- **At 1,000,000 rows, the GPU's advantage isn't guaranteed to be large.** GPU
  acceleration wins by running an operation on thousands of data points in
  parallel, but there's a fixed cost to move data to/from GPU memory and launch
  each CUDA kernel — at 1M rows that fixed cost is a meaningful share of the total
  work, so a well-optimized multi-core CPU engine like Polars can be competitive
  with cuDF/RAPIDS.
- **The gap should widen as the data grows.** Try `N_ORDERS = 10_000_000` or
  `50_000_000` and rerun — GPU compute scales better than CPU compute as volume
  increases, which is a more honest read on RAPIDS' advantage than trusting one
  number at one size.
- **PySpark + cuDF-for-Spark carries more fixed overhead than plain cuDF** (JVM
  startup, jar download, Spark's own planning/shuffle machinery), so for a
  single-machine, 1M-row job, cuDF or Polars will likely start faster — Spark's
  advantage shows up once you outgrow a single machine, which this dataset size
  doesn't test.

## Notes from building this (worth knowing before you run it)

- **Two install-time warnings are expected and harmless**: an `apt-get` warning
  about a third-party R-package repository (unrelated to this project, ships with
  Colab's base image), and a pip dependency warning about `dataproc-spark-connect`
  wanting `pyspark~=4.0.0` (we intentionally pin `pyspark==3.5.1`; we never import
  that package, so the conflict is inert).
- **cuDF's `.query()` only supports numeric, datetime, timedelta, or bool
  columns** — it JIT-compiles the expression via Numba, which can't touch string
  columns. Use boolean-mask filtering (`df[df["col"] == "value"]`) for anything
  involving a string column instead.
- **GPU out-of-memory fixes are often counterintuitive**: increasing
  `spark.sql.shuffle.partitions` (not decreasing it) is usually the right first
  move, since fewer partitions means more data per GPU task, not less.
- **`explain()` under Adaptive Query Execution can be misleading before the query
  has run** — you'll see `AdaptiveSparkPlan isFinalPlan=false` and a CPU-looking
  plan if you inspect it too early. Call `.collect()` first, then `explain()`, to
  see the plan Spark actually used.

## Suggested way to use this project

1. Run `cudf_sql_practice.ipynb` first — simplest setup, no JVM, fastest to iterate on.
2. Run `cudf_vs_polars_sql_practice.ipynb` to get your own CPU-vs-GPU numbers on real
   hardware, at the default 1M rows and again at a larger size.
3. Run `pyspark_rapids_sql_practice.ipynb` to see the same queries expressed in Spark
   SQL/DataFrame syntax, and to compare its startup/overhead against the pure-Python
   versions.
