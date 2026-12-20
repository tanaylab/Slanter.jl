"""
Reorder matrices rows and columns to move high values close to the diagonal.

!!! note

    Instead of providing the limited `oclust` (like the R version), this includes [`ehclust`](@ref), an extended version
    of [hclust](https://github.com/JuliaStats/Clustering.jl/blob/master/src/hclust.jl).
"""
module Slanter

using Reexport
include("enhanced_hclust.jl")
@reexport using .EnhancedHclust

export reorder_hclust
export slanted_orders
export slanted_reorder

using Clustering
using LinearAlgebra
using Statistics
using StatsBase

"""
    function slanted_orders(
        data::AbstractMatrix{<:Real};
        order_rows::Bool=true,
        order_cols::Bool=true,
        squared_order::Bool=true,
        same_order::Bool=false,
        discount_outliers::Bool=true,
        max_spin_count::Integer=10
    )::Tuple{AbstractVector{<:Integer}, AbstractVector{<:Integer}}

Compute rows and columns orders which move high values close to the diagonal.

For a matrix expressing the cross-similarity between two (possibly different) sets of entities, this produces better
results than clustering. This is because clustering does not care about the order of each two sub-partitions. That is,
clustering is as happy with `((2, 1), (4, 3))` as it is with the more sensible `((1, 2), (3, 4))`. As a result,
visualizations of similarities using naive clustering can be misleading.

This situation is worse in Python or R than it is in Julia, where [`ehclust`](@ref) provides the `:gruvaeus_wainer`
and `:banded_anti_robinson` methods to reorder the branches. Still, the method here may be "more suitable" in specific
circumstances (when the data depicts a clear gradient).

# Parameters

  - `data`: A rectangular matrix. If `squared_order`, the values are squared, so a negative value weighs as much as its
    absolute value. Otherwise, the values can't be negative.
  - `order_rows`: Whether to reorder the rows.
  - `order_cols`: Whether to reorder the columns.
  - `squared_order`: Whether to reorder to minimize the l2 norm (otherwise minimizes the l1 norm).
  - `same_order`: Whether to apply the same order to both rows and columns.
  - `discount_outliers`: Whether to do a final order phase discounting outlier values far from the diagonal.
  - `max_spin_count`: How many times to retry improving the solution before giving up.

# Returns

A tuple with two vectors, which contain the order of the rows and the columns.

When both the rows and the columns are reordered, the result is as good as its mirror (both orders reversed). Of the
two, this returns the one closer to the original orders.
"""
Base.@nospecializeinfer function slanted_orders(
    data::AbstractMatrix{<:Real};
    order_rows::Bool = true,
    order_cols::Bool = true,
    squared_order::Bool = true,
    same_order::Bool = false,
    discount_outliers::Bool = true,
    @nospecialize(max_spin_count::Integer = 10),  # NOLINT
)::Tuple{AbstractVector{<:Integer}, AbstractVector{<:Integer}}
    @assert !same_order || (order_rows && order_cols)
    @assert !same_order || size(data, 1) == size(data, 2)
    if !squared_order && any(<(0), data)
        throw(ArgumentError("Negative data with squared_order=false"))
    end

    best_rows_permutation = collect(1:size(data, 1))
    best_cols_permutation = collect(1:size(data, 2))

    if order_rows || order_cols
        squared_data = squared_order ? Float64.(data) .^ 2 : Float64.(data)

        best_rows_permutation, best_cols_permutation = reorder_phase(
            squared_data,
            best_rows_permutation,
            best_cols_permutation;
            order_rows,
            order_cols,
            same_order,
            max_spin_count,
        )

        if discount_outliers
            best_rows_permutation, best_cols_permutation = reorder_phase(
                discounted_outliers(squared_data[best_rows_permutation, best_cols_permutation]),
                best_rows_permutation,
                best_cols_permutation;
                order_rows,
                order_cols,
                same_order,
                max_spin_count,
            )
        end

        # A slant of both axes is as good as its mirror (both orders reversed), so which of the two it ends with would
        # depend on rounding. Take the one closer to the original orders.
        if order_rows && order_cols
            mirrored_closeness = closeness(reverse(best_rows_permutation)) + closeness(reverse(best_cols_permutation))
            if mirrored_closeness > closeness(best_rows_permutation) + closeness(best_cols_permutation)
                best_rows_permutation = reverse(best_rows_permutation)
                best_cols_permutation = reverse(best_cols_permutation)
            end
        end
    end

    return (best_rows_permutation, best_cols_permutation)
end

# How close the `permutation` is to the original order: the sum of each position times the index placed at it, which is
# largest for the original order.
function closeness(permutation::AbstractVector{<:Integer})::Int
    return sum(position * index for (position, index) in enumerate(permutation); init = 0)
end

# Reorder the rows and/or columns of the `data`, which is in the order of the `base_rows_permutation` and the
# `base_cols_permutation`. Return the best orders found, as permutations of the original order.
function reorder_phase(
    data::AbstractMatrix{<:Real},
    base_rows_permutation::AbstractVector{<:Integer},
    base_cols_permutation::AbstractVector{<:Integer};
    order_rows::Bool,
    order_cols::Bool,
    same_order::Bool,
    max_spin_count::Integer,
)::Tuple{AbstractVector{<:Integer}, AbstractVector{<:Integer}}
    rows_count, cols_count = size(data)
    rows_permutation = copy(base_rows_permutation)
    cols_permutation = copy(base_cols_permutation)
    best_rows_permutation = rows_permutation
    best_cols_permutation = cols_permutation
    best_error = nothing
    spinning_count = 0

    # Each spin sorts the rows, then the columns (or both together), by their ideal positions. The best spin is the one
    # whose sorts have the least total error. A spin with no better error than the best adds to the spinning count.
    while true
        was_changed = false
        error = 0.0

        if same_order
            ideal_index = (ideal_row_indices(data) .+ ideal_col_indices(data)) ./ 2
            new_permutation = sortperm(ideal_index)
            error += sort_error(ideal_index, new_permutation)
            was_changed |= new_permutation != 1:rows_count
            data = data[new_permutation, new_permutation]
            rows_permutation = rows_permutation[new_permutation]
            cols_permutation = rows_permutation
        else
            if order_rows
                ideal_row_index = ideal_row_indices(data) .* (rows_count / cols_count)
                new_rows_permutation = sortperm(ideal_row_index)
                error += sort_error(ideal_row_index, new_rows_permutation)
                was_changed |= new_rows_permutation != 1:rows_count
                data = data[new_rows_permutation, :]
                rows_permutation = rows_permutation[new_rows_permutation]
            end

            if order_cols
                ideal_col_index = ideal_col_indices(data) .* (cols_count / rows_count)
                new_cols_permutation = sortperm(ideal_col_index)
                error += sort_error(ideal_col_index, new_cols_permutation)
                was_changed |= new_cols_permutation != 1:cols_count
                data = data[:, new_cols_permutation]
                cols_permutation = cols_permutation[new_cols_permutation]
            end
        end

        if best_error === nothing || error < best_error
            best_error = error
            spinning_count = 0
            best_rows_permutation = rows_permutation
            best_cols_permutation = cols_permutation
        else
            spinning_count += 1
        end

        if !was_changed || spinning_count >= max_spin_count
            return (best_rows_permutation, best_cols_permutation)
        end
    end
end

# The ideal position of each row of the `data`: the mean of the column positions, weighted by the row's values (zero for
# a row without values).
function ideal_row_indices(data::AbstractMatrix{<:Real})::Vector{Float64}
    sum_indexed_rows = vec(sum(data .* transpose(1:size(data, 2)); dims = 2))
    sum_squared_rows = vec(sum(data; dims = 2))
    sum_squared_rows[sum_squared_rows .<= 0] .= 1
    return sum_indexed_rows ./ sum_squared_rows
end

# The ideal position of each column of the `data`: the mean of the row positions, weighted by the column's values (zero
# for a column without values).
function ideal_col_indices(data::AbstractMatrix{<:Real})::Vector{Float64}
    sum_indexed_cols = vec(sum(data .* (1:size(data, 1)); dims = 1))
    sum_squared_cols = vec(sum(data; dims = 1))
    sum_squared_cols[sum_squared_cols .<= 0] .= 1
    return sum_indexed_cols ./ sum_squared_cols
end

# The error of the `permutation` that sorts the `ideal_index`: the squared distances between the position of each entry
# and its ideal position, summed in order.
function sort_error(ideal_index::AbstractVector{<:Real}, permutation::AbstractVector{<:Integer})::Float64
    error = 0.0
    for (position, index) in enumerate(permutation)
        error += (position - ideal_index[index])^2
    end
    return error
end

# The `data` divided by the distance of each entry from the diagonal, which discounts the outliers far from it.
function discounted_outliers(data::AbstractMatrix{<:Real})::AbstractMatrix{<:Real}
    rows_count, cols_count = size(data)

    # Create matrices of indices for easy distance calculation
    row_indices_matrix = repeat(collect(1:rows_count), 1, cols_count)
    col_indices_matrix = transpose(repeat(collect(1:cols_count), 1, rows_count))

    rows_per_col = rows_count / cols_count
    cols_per_row = cols_count / rows_count

    ideal_row_indices_matrix = col_indices_matrix .* rows_per_col
    ideal_col_indices_matrix = row_indices_matrix .* cols_per_row

    row_distance_matrix = row_indices_matrix .- ideal_row_indices_matrix
    col_distance_matrix = col_indices_matrix .- ideal_col_indices_matrix

    weight_matrix = (1 .+ abs.(row_distance_matrix)) .* (1 .+ abs.(col_distance_matrix))
    return data ./ weight_matrix
end

"""
    slanted_reorder(
        data::AbstractMatrix{T};
        order_data::Union{AbstractMatrix{<:Real}, Nothing}=nothing,
        order_rows::Bool=true,
        order_cols::Bool=true,
        squared_order::Bool=true,
        same_order::Bool=false,
        discount_outliers::Bool=true
    )::AbstractMatrix{T} where {T<:Real}

Reorder data rows and columns to move high values close to the diagonal.

Given a matrix expressing the cross-similarity between two (possibly different) sets of entities, this uses
[`slanted_orders`](@ref) to compute the "best" order for visualizing the matrix, then returns the reordered data.

# Parameters

  - `data`: A rectangular matrix to reorder, of non-negative values (unless `order_data` is specified, or
    `squared_order`)).
  - `order_data`: An optional matrix of non-negative values of the same size to use for computing the orders (may be
    negative if `squared_order`).
  - `order_rows`: Whether to reorder the rows.
  - `order_cols`: Whether to reorder the columns.
  - `squared_order`: Whether to reorder to minimize the l2 norm (otherwise minimizes the l1 norm).
  - `same_order`: Whether to apply the same order to both rows and columns.
  - `discount_outliers`: Whether to do a final order phase discounting outlier values far from the diagonal.

# Returns

A matrix of the same shape whose rows and columns are a permutation of the input.
"""
function slanted_reorder(
    data::AbstractMatrix{T};
    order_data::Union{AbstractMatrix{<:Real}, Nothing} = nothing,
    order_rows::Bool = true,
    order_cols::Bool = true,
    squared_order::Bool = true,
    same_order::Bool = false,
    discount_outliers::Bool = true,
)::AbstractMatrix{T} where {T <: Real}
    if isnothing(order_data)
        order_data = data
    end
    @assert size(order_data) == size(data)

    rows_order, columns_order =
        slanted_orders(order_data; order_rows, order_cols, squared_order, same_order, discount_outliers)

    return data[rows_order, columns_order]
end

"""
    reorder_hclust(clusters, order)

Given a clustering of some data, and some ideal order we'd like to use to visualize it, reorder
(but do not modify) the clustering to be as consistent as possible with this ideal order.

# Parameters

  - `clusters`: The existing clustering of the data.
  - `order`: The ideal order we'd like to see the data in.

# Returns

A reordered clustering which is consistent, wherever possible, with the ideal order.
"""
function reorder_hclust(clusters::Hclust{T}, order::AbstractVector{<:Integer})::Hclust{T} where {T <: Real}
    old_of_new = order
    new_of_old = invperm(old_of_new)

    merges = copy(clusters.merges)
    merges_count = size(merges, 1)
    indices_per_merge = Vector{Vector{Int}}(undef, merges_count)
    center_per_merge = Vector{Float64}(undef, merges_count)

    for merge_index in 1:merges_count
        a_index = merges[merge_index, 1]
        b_index = merges[merge_index, 2]

        if a_index < 0
            a_indices = [-a_index]
            a_center = Float64(new_of_old[-a_index])
        else
            a_indices = indices_per_merge[a_index]
            a_center = center_per_merge[a_index]
        end

        if b_index < 0
            b_indices = [-b_index]
            b_center = Float64(new_of_old[-b_index])
        else
            b_indices = indices_per_merge[b_index]
            b_center = center_per_merge[b_index]
        end

        a_members = length(a_indices)
        b_members = length(b_indices)

        merged_center = (a_members * a_center + b_members * b_center) / (a_members + b_members)

        if a_center < b_center
            merged_indices = vcat(a_indices, b_indices)
        else
            merges[merge_index, 1] = b_index
            merges[merge_index, 2] = a_index
            merged_indices = vcat(b_indices, a_indices)
        end

        indices_per_merge[merge_index] = merged_indices
        center_per_merge[merge_index] = merged_center
    end

    # The leaves of the reordered tree, from its root. A tree of a single leaf has no merges.
    if merges_count == 0
        new_order = copy(clusters.order)
    else
        new_order = indices_per_merge[merges_count]
    end

    return Hclust(merges, copy(clusters.heights), new_order, clusters.linkage)
end

end  # module
