/*

This file is part of the mzpeak.h project.  It is subject to the
license specified in the LICENSE file which can be found in the
top-level directory of this repository.

*/

#include "mzpeak/data/signals.h"

#include <chrono>

#include <algorithm>
#include <arrow/record_batch.h>
#include <bit>
#include <map>
#include <memory>
#include <mutex>
#include <parquet/arrow/reader.h>
#include <parquet/statistics.h>

#include "mzpeak/data/array_index.h"
#include "mzpeak/schema/entity_type.h"
#include "mzpeak/util/executor.h"
#include "mzpeak/util/key_runs.h"
#include "mzpeak/util/planner.h"
#include "mzpeak/util/projection.h"

namespace MzPeak::Data {

namespace {

// points(): whether a member allows it, the struct column of the points and
// its m/z and intensity children, the leaf of the index column, and that
// column's first and last value in every row group.
struct Points {
  std::once_flag once;
  bool allowed = false;
  std::size_t top = 0, mz = 0, intensity = 0;
  int32_t leaf = -1;
  std::vector<uint64_t> first, last;
};

// The Points of a member, one object for all of its readers, which share the
// parsed footer (Manager::parquet()): the statistics of every row group, read
// once per reader, were a third of the CPU time of reading a run of 10 GB with
// a reader on each of 128 threads (OpenMS change).
std::shared_ptr<Points> points_of(const Util::Parquet::file_metadata_t& footer)
{
  static std::mutex mutex;
  static std::map<std::weak_ptr<parquet::FileMetaData>, std::weak_ptr<Points>, std::owner_less<>> known;
  std::lock_guard<std::mutex> guard(mutex);
  std::erase_if(known, [](const auto& k) { return k.second.expired(); });
  std::weak_ptr<Points>& slot = known[footer];
  std::shared_ptr<Points> points = slot.lock();
  if (!points) slot = points = std::make_shared<Points>();
  return points;
}

} // namespace

/******************************************************************************/
struct Signals::Impl {
  Impl(std::unique_ptr<Util::Parquet> parquet)
      : parquet_(std::move(parquet))
      , array_index_(parse_array_index())
      , points_(points_of(parquet_->file_metadata()))
  {
  }

  std::shared_ptr<ArrayIndex> parse_array_index() const;

  std::unique_ptr<Util::Parquet> parquet_;
  std::shared_ptr<ArrayIndex> array_index_;

  // peak_dimensions()
  std::once_flag dims_once_;
  std::shared_ptr<const std::vector<ArrayIndex::Dimension>> dims_;

  std::shared_ptr<Points> points_; // points()
};

/******************************************************************************/
std::shared_ptr<ArrayIndex> Signals::Impl::parse_array_index() const
{
  Util::Parquet::file_metadata_t fmd(parquet_->file_metadata());
  EntityType entity_type = parquet_->index_file().entity_type();

  std::string num_key(entity_type.metadata_count_key());
  std::optional<std::size_t> num_entities(parquet_->kv_size_t(fmd, num_key));

  std::string index_key(entity_type.array_index_name());
  auto index_str(parquet_->kv_string(fmd, index_key));
  if (!index_str.has_value()) throw InvalidFormatError("missing array_index");

  namespace json = boost::json;
  boost::system::error_code ec;
  json::value v(json::parse(index_str.value()));
  if (ec) throw MzPeak::JsonError(ec.message());

  if (v.is_object()) {
    auto ai = std::make_shared<ArrayIndex>(entity_type, v.as_object());
    ai->num_entities(num_entities);
    return ai;
  } else {
    throw JsonError("array_index should be a JSON object");
  }
}

/******************************************************************************/
Signals::Signals(std::unique_ptr<Util::Parquet> parquet)
    : impl_(std::make_unique<Impl>(std::move(parquet)))
{
}

/******************************************************************************/
Signals::~Signals() = default;

/******************************************************************************/
const std::shared_ptr<ArrayIndex>& Signals::array_index() const
{
  return impl_->array_index_;
}

/******************************************************************************/
const std::shared_ptr<const std::vector<ArrayIndex::Dimension>>&
Signals::peak_dimensions() const
{
  std::call_once(impl_->dims_once_, [this] {
    auto dims = std::make_shared<std::vector<ArrayIndex::Dimension>>();
    for (auto& d : impl_->array_index_->dimensions()) {
      // Mobility must be selected here too, or the column is never
      // projected and ion_mobility_array() comes back empty however well the
      // decoder handles it.  ims-compact keeps m/z in a non-standard `tof`
      // column; without selecting it the spectrum has no coordinate at all.
      if (d.array_type == Schema::PSI::ArrayType::Mz ||
          d.array_type == Schema::PSI::ArrayType::Intensity ||
          Schema::PSI::is_ion_mobility(d.array_type) ||
          d.name.find("mobility") != std::string::npos ||
          d.name.find("tof") != std::string::npos) {
        dims->push_back(std::move(d));
      }
    }
    impl_->dims_ = std::move(dims);
  });
  return impl_->dims_;
}

/******************************************************************************/
bool Signals::points(uint64_t index,
                     std::vector<double>& mz,
                     std::vector<float>& intensity) const
{
  // Whether the file allows it, decided once.  An error here leaves the
  // answer at "no": select() then reports it as it always did.
  Points& p = *impl_->points_;
  std::call_once(p.once, [this, &p] {
    try {
      const Impl& s = *impl_;
      const auto& dims = *peak_dimensions();
      if (s.array_index_->layout() != ArrayIndex::Layout::Point || dims.size() != 2) {
        return;
      }
      std::optional<Schema::Column> columns[2]; // m/z, intensity
      for (const auto& d : dims) {
        if (d.entries.size() != 1 ||
            d.entries[0].buffer_format != Schema::BufferFormat::Point) {
          return;
        }
        const bool is_mz = d.array_type == Schema::PSI::ArrayType::Mz;
        if (!is_mz && d.array_type != Schema::PSI::ArrayType::Intensity) return;
        // The types Spectrum decodes into, so that no value is converted.
        if (d.type_or_throw() != (is_mz ? Util::Type::Float64 : Util::Type::Float32)) {
          return;
        }
        columns[is_mz ? 0 : 1] = column(d.entries[0]);
      }
      const auto key = column(s.array_index_->entity_type().index_column_name());
      if (!columns[0] || !columns[1] || !key || columns[0]->first->is_root() ||
          columns[1]->first->is_root() ||
          columns[0]->first->index() != columns[1]->first->index()) {
        return;
      }
      p.top = static_cast<std::size_t>(columns[0]->first->index());
      p.mz = static_cast<std::size_t>(columns[0]->second->relative_index());
      p.intensity = static_cast<std::size_t>(columns[1]->second->relative_index());
      p.leaf = key->second->absolute_index();

      // The row groups an index can be in come from the statistics, as the
      // planner takes them: sorted within every group, and no group starting
      // before the one in front of it ends.
      std::vector<uint64_t> first, last;
      const auto fmd = s.parquet_->file_metadata();
      for (int g = 0; g < fmd->num_row_groups(); ++g) {
        const auto chunk = fmd->RowGroup(g)->ColumnChunk(p.leaf);
        if (!s.parquet_->sorted_ascending(g, p.leaf) || !chunk->is_stats_set()) return;
        const auto stats = chunk->statistics();
        if (!stats || !stats->HasMinMax() ||
            stats->physical_type() != parquet::Type::INT64) {
          return;
        }
        const auto typed = std::static_pointer_cast<parquet::Int64Statistics>(stats);
        if (typed->min() < 0 || typed->max() < typed->min() ||
            (g > 0 && static_cast<uint64_t>(typed->min()) < last.back())) {
          return;
        }
        first.push_back(static_cast<uint64_t>(typed->min()));
        last.push_back(static_cast<uint64_t>(typed->max()));
      }
      p.first = std::move(first);
      p.last = std::move(last);
      p.allowed = true;
    } catch (...) {
    }
  });

  if (!p.allowed) return false;

  const std::size_t had_mz = mz.size(), had_intensity = intensity.size();
  const auto undo = [&] {
    mz.resize(had_mz);
    intensity.resize(had_intensity);
    return false;
  };

  // Every group that can hold the index, in file order (an entity may go on
  // in the next group), and in each the batches of its run of rows: the walk
  // of Executor::execute() for a group held as key runs.
  for (auto g = static_cast<std::size_t>(
           std::lower_bound(p.last.begin(), p.last.end(), index) - p.last.begin());
       g < p.first.size() && p.first[g] <= index; ++g) {
    const auto group = impl_->parquet_->row_group(static_cast<int32_t>(g));
    const Util::KeyRuns* runs = group->key_runs.get();
    if (runs == nullptr || runs->leaf != p.leaf) return undo();
    // (index <= p.last[g], which is not negative as int64)
    const auto rows = runs->is_unsigned ? runs->rows(index)
                                        : runs->rows(static_cast<int64_t>(index));
    if (!rows) return undo();
    const auto [first, last] = *rows;

    const auto& offsets = group->row_offset;
    auto b = static_cast<std::size_t>(
        std::upper_bound(offsets.begin(), offsets.end(), first) - offsets.begin());
    for (b = b > 0 ? b - 1 : 0; b < group->batches.size() && offsets[b] < last; ++b) {
      const arrow::RecordBatch& batch = *group->batches[b];
      const int64_t lo = std::max<int64_t>(first - offsets[b], 0);
      const int64_t hi = std::min(last - offsets[b], batch.num_rows());
      if (hi <= lo) continue;
      const arrow::ArrayData& top = *batch.column_data()[p.top];
      if (top.type->id() != arrow::Type::STRUCT || top.GetNullCount() != 0) return undo();
      const arrow::ArrayData& m = *top.child_data[p.mz];
      const arrow::ArrayData& i = *top.child_data[p.intensity];
      if (m.type->id() != arrow::Type::DOUBLE || i.type->id() != arrow::Type::FLOAT ||
          m.GetNullCount() != 0 || i.GetNullCount() != 0) {
        return undo();
      }
      // (a struct's window is not applied to its children: Executor::Impl::array())
      const double* mv = m.GetValues<double>(1) + top.offset;
      const float* iv = i.GetValues<float>(1) + top.offset;
      mz.insert(mz.end(), mv + lo, mv + hi);
      intensity.insert(intensity.end(), iv + lo, iv + hi);
    }
  }
  return true;
}

/******************************************************************************/
std::size_t Signals::record_count() const
{
  auto ne(impl_->array_index_->num_entities());
  if (ne.has_value()) return *ne;

  // Fall back to scanning row-group max statistics on the entity-index column.
  // The index is 0-based and contiguous so COUNT = max_index + 1.
  const std::string prefix = impl_->array_index_->prefix();
  const std::string index_col = [&]() -> std::string {
    switch (impl_->array_index_->entity_type().type().value_or(
        Schema::EntityType::Spectrum)) {
    case Schema::EntityType::Chromatogram:
      return "chromatogram_index";
    case Schema::EntityType::WavelengthSpectrum:
      return "wavelength_spectrum_index";
    default:
      return "spectrum_index";
    }
  }();

  auto dest = impl_->parquet_->field(prefix, index_col);
  if (!dest.has_value()) {
    throw ParquetError("record_count: missing " + prefix + "." + index_col +
                       " column");
  }
  const int col = dest->second->absolute_index();
  auto fmd = impl_->parquet_->file_metadata();
  if (fmd->num_row_groups() == 0) return 0;

  int64_t max_signed = -1;
  for (int g = 0; g < fmd->num_row_groups(); ++g) {
    auto chunk = fmd->RowGroup(g)->ColumnChunk(col);
    if (!chunk->is_stats_set()) continue;
    auto stats = chunk->statistics();
    if (!stats || !stats->HasMinMax()) continue;
    // (by the physical type, not dynamic_pointer_cast: Int64Statistics is a template instance, whose type_info can
    // differ between the images of a process; OpenMS change, see README.OpenMS.md)
    if (stats->physical_type() != parquet::Type::INT64) continue;
    auto typed = std::static_pointer_cast<parquet::Int64Statistics>(stats);
    max_signed = std::max(max_signed, typed->max());
  }

  if (max_signed < 0) {
    if (fmd->num_rows() == 0) return 0;
    throw ParquetError("record_count: no statistics for " + prefix + "." +
                       index_col);
  }
  // The index column is unsigned 64-bit stored with a signed physical type.
  return static_cast<std::size_t>(std::bit_cast<uint64_t>(max_signed)) + 1;
}

/******************************************************************************/
std::optional<Schema::Column> Signals::column(std::string_view name) const
{
  return impl_->parquet_->field(impl_->array_index_->prefix(), name);
}

/******************************************************************************/
std::optional<Schema::Column> Signals::column(const ArrayIndex::Entry& entry) const
{
  return impl_->array_index_->entry_column(*impl_->parquet_->groups(), entry);
}

/******************************************************************************/
std::optional<Schema::Column> Signals::column(const ArrayIndex::Dimension& dim,
                                              Schema::BufferFormat format) const
{
  return dim.entry_with(format).and_then(
      [this](const auto& entry) { return column(entry); });
}

/******************************************************************************/
const std::shared_ptr<Schema::GroupMap>& Signals::groups() const
{
  return impl_->parquet_->groups();
}

/******************************************************************************/
Util::Query::Builder Signals::index() const
{
  auto entity_type = impl_->array_index_->entity_type();
  auto field_name = entity_type.index_column_name();
  auto index_field = column(field_name);

  if (!index_field.has_value()) {
    throw InvalidFormatError("parquet file is missing the index column: " +
                             field_name);
  }

  return Util::Query::Builder(index_field.value());
}

/******************************************************************************/
std::unique_ptr<Util::Slice>
Signals::select(const std::vector<ArrayIndex::Dimension>& projection,
                const Util::Query& query)
{
  Util::Projection columns;

  for (const auto& dim : projection) {
    for (const auto& entry : dim.entries) {
      if (!entry.needed_for_decoding()) continue;

      auto field =
          impl_->array_index_->entry_column(*impl_->parquet_->groups(), entry);
      if (!field.has_value()) {
        throw InvalidFormatError("array entry not present in schema: " + entry.name);
      } else {
        columns.project(field.value());
      }
    }
  }

#ifdef MZPEAK_READ_COUNTERS
  const auto t_plan0 = std::chrono::steady_clock::now();
#endif
  Util::Planner planner = impl_->parquet_->planner(query);
#ifdef MZPEAK_READ_COUNTERS
  Util::count_ns_plan_ctor(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - t_plan0)
                               .count());
#endif
  auto plan = planner.plan();
#ifdef MZPEAK_READ_COUNTERS
  Util::count_ns_plan(std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t_plan0)
                          .count());
#endif

  Util::Executor executor = impl_->parquet_->executor(columns);
  return executor.execute(plan);
}

} // namespace MzPeak::Data
