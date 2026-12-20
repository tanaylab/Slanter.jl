"""
Enhancements of [hclust](https://github.com/JuliaStats/Clustering.jl/blob/master/src/hclust.jl).
"""
module EnhancedHclust

export ehclust

using Clustering
using LinearAlgebra

import Clustering.assertdistancematrix
import Clustering.hclust_minimum
import Clustering.hclust_perm
import Clustering.HclustMerges
import Clustering.HclustTrees
import Clustering.MaximumDistance
import Clustering.merge_trees!
import Clustering.MinimalDistance
import Clustering.nearest_neighbor
import Clustering.nnodes
import Clustering.ntrees
import Clustering.orderbranches_r!
import Clustering.ReducibleMetric
import Clustering.Symmetric
import Clustering.tree_size
import Clustering.update!
import Clustering.update_distances_upon_merge!

## Ward and average linkage, with the exact Lance-Williams updates. Clustering.jl clamps each updated distance to at
## least the smaller of the two old ones. That only guards against floating point errors when the merged trees are
## nearest neighbors, but grouped and ordered clustering also merge trees that aren't, so the clamp would change their
## exact distances.
struct UnclampedWardDistance{T} <: ReducibleMetric{T}
    UnclampedWardDistance(::AbstractMatrix{T}) where {T <: Real} = new{typeof(one(T) / 2)}()
end

struct UnclampedAverageDistance{T} <: ReducibleMetric{T}
    UnclampedAverageDistance(::AbstractMatrix{T}) where {T <: Real} = new{typeof(one(T) / 2)}()
end

## Update the distance `d[k, i]` (`k < i`) after the `j`-th tree was merged into the `i`-th tree.
@inline function update!(
    ::UnclampedWardDistance{T},
    d::AbstractMatrix{T},
    k::Integer,
    i::Integer,
    d_ij::T,
    d_kj::T,
    ni::Integer,
    nj::Integer,
    nk::Integer,
)::Nothing where {T <: Real}
    @inbounds d[k, i] = ((ni + nk) * d[k, i] + (nj + nk) * d_kj - nk * d_ij) / (ni + nj + nk)
    return nothing
end

@inline function update!(
    ::UnclampedAverageDistance{T},
    d::AbstractMatrix{T},
    k::Integer,
    i::Integer,
    ::T,
    d_kj::T,
    ni::Integer,
    nj::Integer,
    ::Integer,
)::Nothing where {T <: Real}
    @inbounds d[k, i] = (ni * d[k, i] + nj * d_kj) / (ni + nj)
    return nothing
end

## Given a hierarchical cluster and some ideal positions of the leaves,
## reorder the branches so they will be the most compatible with these positions.
##
## This modifies the `Hclust` in-place, instead of the normal API of  `orderbranches_...`,
## because we
function orderbranches_bypositions!(hmer::HclustMerges, positions::AbstractVector{<:Real})::Nothing
    # Sum and num of positions of leaves of each node.
    node_summaries = Vector{Tuple{Float64, Int}}(undef, nnodes(hmer) - 1)

    for v in 1:(nnodes(hmer) - 1)
        @inbounds vl = hmer.mleft[v]
        @inbounds vr = hmer.mright[v]

        if vl < 0
            @inbounds l_center = l_sum = positions[-vl]
            l_num = 1
        else
            @inbounds l_sum, l_num = node_summaries[vl]
            l_center = l_sum / l_num
        end

        if vr < 0
            @inbounds r_center = r_sum = positions[-vr]
            r_num = 1
        else
            @inbounds r_sum, r_num = node_summaries[vr]
            r_center = r_sum / r_num
        end

        if l_center > r_center
            @inbounds hmer.mleft[v] = vr
            @inbounds hmer.mright[v] = vl
        end

        @inbounds node_summaries[v] = (l_sum + r_sum, l_num + r_num)
    end

    return nothing
end

## The numbered levels of the leaves, which fix the order of some of them. Two leaves in different numbered groups, or
## in different numbered subgroups of the same group, keep the order of their numbers.
struct NumberedLevels
    group_per_leaf::Vector{Int}
    subgroup_per_leaf::Vector{Int}
    is_numbered_groups::Bool
    is_numbered_subgroups::Bool
end

## The numbered levels of the `groups` and `subgroups`, or `nothing` if neither is numbered.
function numbered_levels(
    groups::Union{AbstractVector, Nothing},
    subgroups::Union{AbstractVector, Nothing},
)::Union{NumberedLevels, Nothing}
    if groups === nothing
        return nothing
    end
    is_numbered_groups = groups isa AbstractVector{<:Integer}
    is_numbered_subgroups = subgroups isa AbstractVector{<:Integer}
    if !is_numbered_groups && !is_numbered_subgroups
        return nothing
    else
        group_per_leaf = level_index_per_entry(groups)
        if subgroups === nothing
            subgroup_per_leaf = zeros(Int, length(groups))
        else
            subgroup_per_leaf = level_index_per_entry(subgroups)
        end
        return NumberedLevels(group_per_leaf, subgroup_per_leaf, is_numbered_groups, is_numbered_subgroups)
    end
end

## The (group, subgroup) pairs of the leaves of a node of the tree.
function node_level_pairs(
    node::Integer,
    levels::NumberedLevels,
    pairs_per_merge::Vector{Set{Tuple{Int, Int}}},
)::Set{Tuple{Int, Int}}
    if node < 0
        return Set([(levels.group_per_leaf[-node], levels.subgroup_per_leaf[-node])])
    else
        return pairs_per_merge[node]
    end
end

## Whether the numbered `levels` fix the order of some leaf of the `first_pairs` and some leaf of the `second_pairs`.
function has_fixed_order(levels::NumberedLevels, first_pairs::AbstractSet, second_pairs::AbstractSet)::Bool
    for (first_group, first_subgroup) in first_pairs
        for (second_group, second_subgroup) in second_pairs
            if first_group != second_group
                if levels.is_numbered_groups
                    return true
                end
            elseif first_subgroup != second_subgroup && levels.is_numbered_subgroups
                return true
            end
        end
    end
    return false
end

## Whether each merge of the tree is forced, that is, whether some leaf of one of its sub-trees has a fixed order with
## some leaf of the other.
function forced_per_merge(hmer::HclustMerges, levels::Union{NumberedLevels, Nothing})::Vector{Bool}
    n_merges = nnodes(hmer) - 1
    is_forced_per_merge = zeros(Bool, n_merges)
    if levels !== nothing
        pairs_per_merge = Vector{Set{Tuple{Int, Int}}}(undef, n_merges)
        for merge_index in 1:n_merges
            left_pairs = node_level_pairs(hmer.mleft[merge_index], levels, pairs_per_merge)
            right_pairs = node_level_pairs(hmer.mright[merge_index], levels, pairs_per_merge)
            is_forced_per_merge[merge_index] = has_fixed_order(levels, left_pairs, right_pairs)
            pairs_per_merge[merge_index] = union(left_pairs, right_pairs)
        end
    end
    return is_forced_per_merge
end

## The ways a merge may place its two sub-trees, as whether it swaps them, flips the left one and flips the right one.
## Of equally near choices, the first wins.
const GRUVAEUS_WAINER_ARRANGEMENTS = (
    (false, true, false),
    (false, false, true),
    (false, true, true),
    (true, false, false),
    (true, true, false),
    (true, false, true),
    (true, true, true),
)

## Order the branches of the tree by the Gruvaeus and Wainer method. Each merge places its two sub-trees so that their
## nearest end leaves are next to each other, flipping either or both sub-trees, or swapping them, as needed. Of equally
## near choices, the first wins, in this order: keeping both sub-trees, flipping the left one, flipping the right one,
## flipping both, and then the same with the sub-trees swapped.
##
## Numbered `levels` (see `NumberedLevels`) keep the order of their numbers, which the tree must already be in. A merge
## is forced if some leaf of one of its sub-trees has a fixed order with some leaf of the other, and is free otherwise.
## A forced merge is never swapped. Flipping a sub-tree swaps each free merge in it and keeps the order of each forced
## merge, so it is the mirror image of the sub-tree as far as the numbers allow. Each merge tracks its end leaves both
## as placed and as flipped. Without numbered levels every merge is free, a flip is the mirror image, and a swap is
## never nearer than the flips.
Base.@nospecializeinfer function orderbranches_gruvaeus_wainer!(
    hmer::HclustMerges,
    d::AbstractMatrix,
    @nospecialize(levels::Union{NumberedLevels, Nothing}),
)::Nothing
    n_merges = nnodes(hmer) - 1
    if n_merges == 0
        return nothing
    end

    first_leaf_per_merge = Vector{Int}(undef, n_merges)
    last_leaf_per_merge = Vector{Int}(undef, n_merges)
    flipped_first_leaf_per_merge = Vector{Int}(undef, n_merges)
    flipped_last_leaf_per_merge = Vector{Int}(undef, n_merges)
    is_flipped_per_merge = zeros(Bool, n_merges)
    is_swapped_per_merge = zeros(Bool, n_merges)
    # `forced_per_merge` reads the levels for each merge, so it specializes on the levels.
    is_forced_per_merge = Core.invokelatest(forced_per_merge, hmer, levels)::Vector{Bool}  # NOFLOSS

    for merge_index in 1:n_merges
        left_node = hmer.mleft[merge_index]
        right_node = hmer.mright[merge_index]
        left_ends = node_end_leaves(left_node, first_leaf_per_merge, last_leaf_per_merge)
        flipped_left_ends = node_end_leaves(left_node, flipped_first_leaf_per_merge, flipped_last_leaf_per_merge)
        right_ends = node_end_leaves(right_node, first_leaf_per_merge, last_leaf_per_merge)
        flipped_right_ends = node_end_leaves(right_node, flipped_first_leaf_per_merge, flipped_last_leaf_per_merge)
        is_forced = is_forced_per_merge[merge_index]

        is_swapped = false
        is_left_flipped = false
        is_right_flipped = false
        nearest_distance = d[left_ends[2], right_ends[1]]
        for (is_swap, is_left_flip, is_right_flip) in GRUVAEUS_WAINER_ARRANGEMENTS
            if is_swap && is_forced
                continue
            end
            placed_left_first, placed_left_last = is_left_flip ? flipped_left_ends : left_ends
            placed_right_first, placed_right_last = is_right_flip ? flipped_right_ends : right_ends
            if is_swap
                distance = d[placed_right_last, placed_left_first]
            else
                distance = d[placed_left_last, placed_right_first]
            end
            if distance < nearest_distance
                nearest_distance = distance
                is_swapped = is_swap
                is_left_flipped = is_left_flip
                is_right_flipped = is_right_flip
            end
        end

        if is_left_flipped && left_node > 0
            is_flipped_per_merge[left_node] = true
        end
        if is_right_flipped && right_node > 0
            is_flipped_per_merge[right_node] = true
        end

        ## The end leaves of each sub-tree as placed, and as flipped from there.
        placed_left_ends, other_left_ends =
            is_left_flipped ? (flipped_left_ends, left_ends) : (left_ends, flipped_left_ends)
        placed_right_ends, other_right_ends =
            is_right_flipped ? (flipped_right_ends, right_ends) : (right_ends, flipped_right_ends)
        if is_swapped
            is_swapped_per_merge[merge_index] = true
            first_ends, second_ends = placed_right_ends, placed_left_ends
            other_first_ends, other_second_ends = other_right_ends, other_left_ends
        else
            first_ends, second_ends = placed_left_ends, placed_right_ends
            other_first_ends, other_second_ends = other_left_ends, other_right_ends
        end

        first_leaf_per_merge[merge_index] = first_ends[1]
        last_leaf_per_merge[merge_index] = second_ends[2]
        if is_forced
            flipped_first_leaf_per_merge[merge_index] = other_first_ends[1]
            flipped_last_leaf_per_merge[merge_index] = other_second_ends[2]
        else
            flipped_first_leaf_per_merge[merge_index] = other_second_ends[1]
            flipped_last_leaf_per_merge[merge_index] = other_first_ends[2]
        end
    end

    ## A flipped sub-tree flips each sub-tree inside it. A flipped free merge lists its sub-trees in reverse, and a
    ## flipped forced merge keeps their order. A swapped merge lists its right sub-tree first.
    order = Int[]
    nodes_stack = [(n_merges, false)]
    while !isempty(nodes_stack)
        node, is_reversed = pop!(nodes_stack)
        if node < 0
            push!(order, -node)
        else
            is_reversed = is_reversed != is_flipped_per_merge[node]
            if is_swapped_per_merge[node]
                first_node, second_node = hmer.mright[node], hmer.mleft[node]
            else
                first_node, second_node = hmer.mleft[node], hmer.mright[node]
            end
            if is_reversed && !is_forced_per_merge[node]
                first_node, second_node = second_node, first_node
            end
            push!(nodes_stack, (second_node, is_reversed), (first_node, is_reversed))
        end
    end

    orderbranches_bypositions!(hmer, invperm(order))
    return nothing
end

## The first and last leaves of a node of the tree, in its current orientation.
function node_end_leaves(
    node::Integer,
    first_leaf_per_merge::AbstractVector{<:Integer},
    last_leaf_per_merge::AbstractVector{<:Integer},
)::Tuple{Int, Int}
    if node < 0
        return (-node, -node)
    else
        return (first_leaf_per_merge[node], last_leaf_per_merge[node])
    end
end

## The banded anti-Robinson branch order (Earle and Hurley, "Advances in dendrogram seriation for application to
## visualization", JCGS 2015, as in R's `DendSer`). The cost of an order adds the distance of each two leaves at most
## `band` positions apart, weighted by `band + 1` minus their offset, with `band` a fifth of the leaves (at least 2).
## Starting from the Gruvaeus and Wainer order, each pass visits the merges from the root down. Each merge tries some
## moves, and keeps the one which lowers the cost the most, if any. With fewer than `BANDED_ANTI_ROBINSON_MANY_LEAVES`
## leaves, the moves are every mix of flipping the first sub-tree, the second one and the whole merge. Otherwise they
## are flipping the merge and swapping its sub-trees. The search stops after a pass which keeps no move, or which lowers
## the cost by less than `BANDED_ANTI_ROBINSON_MIN_PASS_GAIN` of it, or after `BANDED_ANTI_ROBINSON_MAX_PASSES` passes.
const BANDED_ANTI_ROBINSON_MANY_LEAVES = 300
const BANDED_ANTI_ROBINSON_MAX_PASSES = 10
const BANDED_ANTI_ROBINSON_MIN_PASS_GAIN = 1e-3

## The moves of a merge with few leaves, as whether they flip its first sub-tree, its second one, and then the whole
## merge, in the order of `DendSer`. Of equally good moves, the first wins.
const FEW_LEAVES_MOVES = (
    (false, false, true),
    (true, false, true),
    (false, true, true),
    (true, true, true),
    (true, false, false),
    (false, true, false),
    (true, true, false),
)

## The state of the banded anti-Robinson search. The distances are kept in the current order of the leaves, so the
## change in cost of a move reads only the pairs it changes. They are kept as `Float32` to halve the memory they take,
## and changes in cost are summed as `Float64`. Each merge knows which of its sub-trees is placed first, and where it
## starts. A flip of a merge is pending until the merge is visited, and then passes to its sub-trees.
struct BandedAntiRobinsonState
    ordered_distances::Matrix{Float32}
    order::Vector{Int}
    band::Int
    is_forced_per_merge::Vector{Bool}
    is_forced_inside_per_merge::Vector{Bool}
    size_per_merge::Vector{Int}
    first_node_per_merge::Vector{Int}
    second_node_per_merge::Vector{Int}
    start_per_merge::Vector{Int}
    is_pending_flip_per_merge::Vector{Bool}
    position_per_leaf::Vector{Int}
end

## Order the branches of the tree by the banded anti-Robinson cost. Each merge of the tree must place its left sub-tree
## first, as `orderbranches_bypositions!` does. Numbered `levels` (see `NumberedLevels`) keep the order of their
## numbers, which the tree must already be in. A forced merge is never swapped, and a flip keeps the
## order of each forced merge in it, as in `orderbranches_gruvaeus_wainer!`.
Base.@nospecializeinfer function orderbranches_banded_anti_robinson!(
    hmer::HclustMerges,
    @nospecialize(d::AbstractMatrix),
    @nospecialize(levels::Union{NumberedLevels, Nothing}),
)::Nothing
    n_leaves = nnodes(hmer)
    if n_leaves < 2
        return nothing
    end

    # `banded_anti_robinson_state` reads each distance, so it specializes on the distances.
    state = Core.invokelatest(banded_anti_robinson_state, hmer, d, levels)::BandedAntiRobinsonState  # NOFLOSS
    is_few_leaves = n_leaves < BANDED_ANTI_ROBINSON_MANY_LEAVES
    cost = ordered_cost(state)
    for _ in 1:BANDED_ANTI_ROBINSON_MAX_PASSES
        pass_change, n_kept_moves = banded_anti_robinson_pass!(state, is_few_leaves)
        is_small_gain = -pass_change < BANDED_ANTI_ROBINSON_MIN_PASS_GAIN * cost
        cost += pass_change
        if n_kept_moves == 0 || is_small_gain
            break
        end
    end

    orderbranches_bypositions!(hmer, invperm(state.order))
    return nothing
end

Base.@nospecializeinfer function banded_anti_robinson_state(
    hmer::HclustMerges,
    d::AbstractMatrix,
    @nospecialize(levels::Union{NumberedLevels, Nothing}),
)::BandedAntiRobinsonState
    n_leaves = nnodes(hmer)
    n_merges = n_leaves - 1
    order = invperm(hclust_perm(hmer))

    ordered_distances = Matrix{Float32}(undef, n_leaves, n_leaves)
    for column in 1:n_leaves
        column_leaf = order[column]
        for row in 1:n_leaves
            ordered_distances[row, column] = d[order[row], column_leaf]
        end
    end

    # `forced_per_merge` reads the levels for each merge, so it specializes on the levels.
    is_forced_per_merge = Core.invokelatest(forced_per_merge, hmer, levels)::Vector{Bool}  # NOFLOSS
    is_forced_inside_per_merge = copy(is_forced_per_merge)
    size_per_merge = Vector{Int}(undef, n_merges)
    for merge_index in 1:n_merges
        left_node = hmer.mleft[merge_index]
        right_node = hmer.mright[merge_index]
        size_per_merge[merge_index] = node_size(left_node, size_per_merge) + node_size(right_node, size_per_merge)
        for node in (left_node, right_node)
            if node > 0 && is_forced_inside_per_merge[node]
                is_forced_inside_per_merge[merge_index] = true
            end
        end
    end

    return BandedAntiRobinsonState(
        ordered_distances,
        order,
        max(2, div(n_leaves, 5)),
        is_forced_per_merge,
        is_forced_inside_per_merge,
        size_per_merge,
        copy(hmer.mleft),
        copy(hmer.mright),
        zeros(Int, n_merges),
        zeros(Bool, n_merges),
        zeros(Int, n_leaves),
    )
end

## The number of leaves of a node of the tree.
function node_size(node::Integer, size_per_merge::AbstractVector{<:Integer})::Int
    if node < 0
        return 1
    else
        return size_per_merge[node]
    end
end

## The banded anti-Robinson cost of the current order.
function ordered_cost(state::BandedAntiRobinsonState)::Float64
    ordered_distances = state.ordered_distances
    band = state.band
    cost = 0.0
    for column in 2:size(ordered_distances, 1)
        for row in max(1, column - band):(column - 1)
            cost += (band + 1 - (column - row)) * ordered_distances[row, column]
        end
    end
    return cost
end

## One pass of the banded anti-Robinson search, from the root down. Returns the change in cost and the number of kept
## moves.
function banded_anti_robinson_pass!(state::BandedAntiRobinsonState, is_few_leaves::Bool)::Tuple{Float64, Int}
    n_merges = length(state.size_per_merge)
    pass_change = 0.0
    n_kept_moves = 0
    state.start_per_merge[n_merges] = 1
    for merge_index in n_merges:-1:1
        resolve_pending_flip!(state, merge_index)
        if is_few_leaves
            move_change = move_few_leaves_merge!(state, merge_index)
        else
            move_change = move_many_leaves_merge!(state, merge_index)
        end
        if move_change < 0
            pass_change += move_change
            n_kept_moves += 1
        end

        start = state.start_per_merge[merge_index]
        first_node = state.first_node_per_merge[merge_index]
        second_node = state.second_node_per_merge[merge_index]
        if first_node > 0
            state.start_per_merge[first_node] = start
        end
        if second_node > 0
            state.start_per_merge[second_node] = start + node_size(first_node, state.size_per_merge)
        end
    end
    return (pass_change, n_kept_moves)
end

## Apply the pending flip of a merge: a free merge swaps which sub-tree is placed first, and the flip passes to both
## sub-trees.
function resolve_pending_flip!(state::BandedAntiRobinsonState, merge_index::Integer)::Nothing
    if state.is_pending_flip_per_merge[merge_index]
        state.is_pending_flip_per_merge[merge_index] = false
        if !state.is_forced_per_merge[merge_index]
            swap_merge_nodes!(state, merge_index)
        end
        toggle_pending_flip!(state, state.first_node_per_merge[merge_index])
        toggle_pending_flip!(state, state.second_node_per_merge[merge_index])
    end
    return nothing
end

function toggle_pending_flip!(state::BandedAntiRobinsonState, node::Integer)::Nothing
    if node > 0
        state.is_pending_flip_per_merge[node] = !state.is_pending_flip_per_merge[node]
    end
    return nothing
end

function swap_merge_nodes!(state::BandedAntiRobinsonState, merge_index::Integer)::Nothing
    state.first_node_per_merge[merge_index], state.second_node_per_merge[merge_index] =
        state.second_node_per_merge[merge_index], state.first_node_per_merge[merge_index]
    return nothing
end

## Try the moves of a merge of a tree with many leaves: flipping the merge, or swapping its sub-trees. Keep the better
## one if it lowers the cost, and return its change in cost (or zero).
function move_many_leaves_merge!(state::BandedAntiRobinsonState, merge_index::Integer)::Float64
    start = state.start_per_merge[merge_index]
    stop = start + state.size_per_merge[merge_index] - 1
    split = start + node_size(state.first_node_per_merge[merge_index], state.size_per_merge)

    if state.is_forced_inside_per_merge[merge_index]
        flipped_positions = flipped_node_positions(state, merge_index, start)
        flip_change = moved_change(state, start, stop, flipped_positions)
    else
        flipped_positions = nothing
        flip_change = mirror_change(state, start, stop)
    end

    if state.is_forced_per_merge[merge_index] || stop - start == 1
        swap_change = Inf
    else
        swap_change = swapped_change(state, start, split, stop)
    end

    if flip_change <= swap_change && flip_change < 0
        if flipped_positions === nothing
            reverse_positions!(state, start, stop)
        else
            move_positions!(state, start, flipped_positions)
        end
        flip_merge!(state, merge_index)
        return flip_change
    elseif swap_change < flip_change && swap_change < 0
        reverse_positions!(state, start, split - 1)
        reverse_positions!(state, split, stop)
        reverse_positions!(state, start, stop)
        swap_merge_nodes!(state, merge_index)
        return swap_change
    else
        return 0.0
    end
end

## Try the moves of a merge of a tree with few leaves (see `FEW_LEAVES_MOVES`). Keep the best one if it lowers the
## cost, and return its change in cost (or zero). A flipped sub-tree flipped again is back to its current order.
function move_few_leaves_merge!(state::BandedAntiRobinsonState, merge_index::Integer)::Float64
    start = state.start_per_merge[merge_index]
    stop = start + state.size_per_merge[merge_index] - 1
    first_node = state.first_node_per_merge[merge_index]
    second_node = state.second_node_per_merge[merge_index]
    split = start + node_size(first_node, state.size_per_merge)
    is_forced = state.is_forced_per_merge[merge_index]

    first_positions = collect(start:(split - 1))
    second_positions = collect(split:stop)
    flipped_first_positions = flipped_node_positions(state, first_node, start)
    flipped_second_positions = flipped_node_positions(state, second_node, split)

    best_change = Inf
    best_move = FEW_LEAVES_MOVES[1]
    best_positions = first_positions
    for move in FEW_LEAVES_MOVES
        is_first_flip, is_second_flip, is_merge_flip = move
        if (is_first_flip && first_node < 0) || (is_second_flip && second_node < 0)
            continue
        end
        if is_merge_flip
            first_part = is_first_flip ? first_positions : flipped_first_positions
            second_part = is_second_flip ? second_positions : flipped_second_positions
            if is_forced
                positions = vcat(first_part, second_part)
            else
                positions = vcat(second_part, first_part)
            end
        else
            first_part = is_first_flip ? flipped_first_positions : first_positions
            second_part = is_second_flip ? flipped_second_positions : second_positions
            positions = vcat(first_part, second_part)
        end
        change = moved_change(state, start, stop, positions)
        if change < best_change
            best_change = change
            best_move = move
            best_positions = positions
        end
    end

    if best_change < 0
        is_first_flip, is_second_flip, is_merge_flip = best_move
        move_positions!(state, start, best_positions)
        if is_first_flip
            toggle_pending_flip!(state, first_node)
        end
        if is_second_flip
            toggle_pending_flip!(state, second_node)
        end
        if is_merge_flip
            flip_merge!(state, merge_index)
        end
        return best_change
    else
        return 0.0
    end
end

function flip_merge!(state::BandedAntiRobinsonState, merge_index::Integer)::Nothing
    state.is_pending_flip_per_merge[merge_index] = true
    resolve_pending_flip!(state, merge_index)
    return nothing
end

## The current positions of the leaves of a node starting at `start`, in the order a flip of the node puts them. A flip
## reverses the order of the sub-trees of each free merge in it, and keeps the order of each forced merge. The pending
## flips inside the node are applied on the way down.
function flipped_node_positions(state::BandedAntiRobinsonState, node::Integer, start::Integer)::Vector{Int}
    if node < 0
        return [start]
    end

    for position in start:(start + state.size_per_merge[node] - 1)
        state.position_per_leaf[state.order[position]] = position
    end

    positions = Int[]
    nodes_stack = [(node, false)]
    while !isempty(nodes_stack)
        stacked_node, is_inherited_flip = pop!(nodes_stack)
        if stacked_node < 0
            push!(positions, state.position_per_leaf[-stacked_node])
        else
            is_pending_flip = is_inherited_flip != state.is_pending_flip_per_merge[stacked_node]
            first_node = state.first_node_per_merge[stacked_node]
            second_node = state.second_node_per_merge[stacked_node]
            if !state.is_forced_per_merge[stacked_node] && !is_pending_flip
                first_node, second_node = second_node, first_node
            end
            push!(nodes_stack, (second_node, is_pending_flip), (first_node, is_pending_flip))
        end
    end
    return positions
end

## The change in cost from mirroring the positions `start` to `stop`. Pairs inside keep their offsets, so only pairs
## which cross the edges of the range change.
function mirror_change(state::BandedAntiRobinsonState, start::Integer, stop::Integer)::Float64
    ordered_distances = state.ordered_distances
    band = state.band
    change = 0.0
    @inbounds for other in max(1, start - band):(start - 1)
        other_change = 0.0
        @simd for position in start:min(stop, other + band)
            other_change +=
                (band + 1 - (position - other)) * (
                    Float64(ordered_distances[start + stop - position, other]) -
                    Float64(ordered_distances[position, other])
                )
        end
        change += other_change
    end
    @inbounds for other in (stop + 1):min(size(ordered_distances, 1), stop + band)
        other_change = 0.0
        @simd for position in max(start, other - band):stop
            other_change +=
                (band + 1 - (other - position)) * (
                    Float64(ordered_distances[start + stop - position, other]) -
                    Float64(ordered_distances[position, other])
                )
        end
        change += other_change
    end
    return change
end

## The change in cost from swapping the positions `start` to `split - 1` with the positions `split` to `stop`. Pairs
## inside each part keep their offsets, so only pairs between the parts, and pairs which cross the edges of the range,
## change.
function swapped_change(state::BandedAntiRobinsonState, start::Integer, split::Integer, stop::Integer)::Float64
    ordered_distances = state.ordered_distances
    band = state.band
    first_length = split - start
    second_length = stop - split + 1
    total_length = stop - start + 1
    change = 0.0

    ## The pairs between the parts which are within the band before the swap, and then the ones within it after it.
    @inbounds for second_position in split:min(stop, split - 1 + band)
        change -= weighted_sum(state, max(start, second_position - band):(split - 1), second_position, 0)
    end
    @inbounds for second_position in max(split, start + total_length - band):stop
        change += weighted_sum(
            state,
            start:min(split - 1, second_position - total_length + band),
            second_position,
            total_length,
        )
    end

    @inbounds for other in max(1, start - band):(start - 1)
        change -= weighted_sum(state, start:min(split - 1, other + band), other, 0)
        change += weighted_sum(state, start:min(split - 1, other + band - second_length), other, second_length)
        change -= weighted_sum(state, split:min(stop, other + band), other, 0)
        change += weighted_sum(state, split:min(stop, other + band + first_length), other, -first_length)
    end
    @inbounds for other in (stop + 1):min(size(ordered_distances, 1), stop + band)
        change -= weighted_sum(state, max(start, other - band):(split - 1), other, 0)
        change += weighted_sum(state, max(start, other - band - second_length):(split - 1), other, second_length)
        change -= weighted_sum(state, max(split, other - band):stop, other, 0)
        change += weighted_sum(state, max(split, other - band + first_length):stop, other, -first_length)
    end
    return change
end

## The weighted sum of the distances of the leaves at `positions` from the leaf at `other`, if the leaves were moved by
## `shift`. All the moved leaves must be within the band of `other`.
@inline function weighted_sum(
    state::BandedAntiRobinsonState,
    positions::UnitRange{<:Integer},
    other::Integer,
    shift::Integer,
)::Float64
    ordered_distances = state.ordered_distances
    band = state.band
    total = 0.0
    @inbounds @simd for position in positions
        total += (band + 1 - abs(position + shift - other)) * Float64(ordered_distances[position, other])
    end
    return total
end

## The change in cost from moving the leaves at `start` to `stop`, so that each new position holds the leaf at the
## matching entry of `source_positions`. It compares the old and new distances of each pair of positions within the
## band, of which at least one is in the range.
function moved_change(
    state::BandedAntiRobinsonState,
    start::Integer,
    stop::Integer,
    source_positions::AbstractVector{<:Integer},
)::Float64
    ordered_distances = state.ordered_distances
    band = state.band
    change = 0.0
    @inbounds for new_position in start:stop
        new_source = source_positions[new_position - start + 1]
        for other_position in (new_position + 1):min(stop, new_position + band)
            change +=
                (band + 1 - (other_position - new_position)) * (
                    Float64(ordered_distances[new_source, source_positions[other_position - start + 1]]) -
                    Float64(ordered_distances[new_position, other_position])
                )
        end
    end
    @inbounds for other in max(1, start - band):(start - 1), new_position in start:min(stop, other + band)
        change +=
            (band + 1 - (new_position - other)) * (
                Float64(ordered_distances[source_positions[new_position - start + 1], other]) -
                Float64(ordered_distances[new_position, other])
            )
    end
    @inbounds for other in (stop + 1):min(size(ordered_distances, 1), stop + band),
        new_position in max(start, other - band):stop

        change +=
            (band + 1 - (other - new_position)) * (
                Float64(ordered_distances[source_positions[new_position - start + 1], other]) -
                Float64(ordered_distances[new_position, other])
            )
    end
    return change
end

## Reverse the leaves at the positions `start` to `stop`, with the rows and columns of their distances.
function reverse_positions!(state::BandedAntiRobinsonState, start::Integer, stop::Integer)::Nothing
    ordered_distances = state.ordered_distances
    n_leaves = size(ordered_distances, 1)
    reverse!(view(state.order, start:stop))
    @inbounds for column in 1:n_leaves
        reverse!(view(ordered_distances, start:stop, column))
    end
    @inbounds for offset in 0:(div(stop - start + 1, 2) - 1)
        first_column = start + offset
        second_column = stop - offset
        @simd for row in 1:n_leaves
            ordered_distances[row, first_column], ordered_distances[row, second_column] =
                ordered_distances[row, second_column], ordered_distances[row, first_column]
        end
    end
    return nothing
end

## Move the leaves at `start` and on, so that each new position holds the leaf at the matching entry of
## `source_positions`, with the rows and columns of their distances.
function move_positions!(
    state::BandedAntiRobinsonState,
    start::Integer,
    source_positions::AbstractVector{<:Integer},
)::Nothing
    ordered_distances = state.ordered_distances
    range = start:(start + length(source_positions) - 1)
    state.order[range] .= state.order[source_positions]
    row_buffer = Vector{Float32}(undef, length(source_positions))
    @inbounds for column in 1:size(ordered_distances, 1)
        for (index, source_position) in enumerate(source_positions)
            row_buffer[index] = ordered_distances[source_position, column]
        end
        ordered_distances[range, column] .= row_buffer
    end
    ordered_distances[:, range] .= ordered_distances[:, source_positions]
    return nothing
end

function hclust_ordered(
    d::AbstractMatrix,
    order::AbstractVector{<:Integer},
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    dd = copyto!(Matrix{T}(undef, size(d)...), d)
    htre = HclustTrees{T}(size(d, 1))
    tree_in_position = copyto!(Vector{Int}(undef, length(order)), order)
    position_of_tree = invperm(tree_in_position)
    return ordered_clustering(dd, htre, metric, tree_in_position, position_of_tree)
end

function ordered_clustering(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
    tree_in_position::Vector{Int},
    position_of_tree::Vector{Int},
)::HclustMerges{T} where {T <: Real}
    while ntrees(htre) > 1
        # Find the nearest adjacent trees in-order.
        NN_r_pos = 0
        NN_l_tree = 0
        NN_r_tree = 0
        NN_lo_tree = 0
        NN_hi_tree = 0
        NNmindist = typemax(T)

        for i in 1:(ntrees(htre) - 1)
            l_pos = i
            r_pos = i + 1
            l_tree = tree_in_position[l_pos]
            r_tree = tree_in_position[r_pos]
            if l_tree < r_tree
                lo_tree, hi_tree = l_tree, r_tree
            else
                lo_tree, hi_tree = r_tree, l_tree
            end
            dist = dd[lo_tree, hi_tree]

            if l_pos == 1 || dist < NNmindist
                NNmindist = dist
                NN_r_pos = r_pos
                NN_l_tree = l_tree
                NN_r_tree = r_tree
                NN_lo_tree = lo_tree
                NN_hi_tree = hi_tree
            end
        end

        ## Needed because, for example, minimal distance can actually go down when we merge more trees (if grouped).
        min_height = 0
        for tree_id in (htre.id[NN_l_tree], htre.id[NN_r_tree])
            if tree_id > 0
                min_height = max(min_height, htre.merges.heights[tree_id])
            end
        end

        last_tree = ntrees(htre)
        ## update the distance matrix (while the trees are not merged yet)
        ## TODO: This isn't optimal. We only need the distances of adjacent trees.
        update_distances_upon_merge!(dd, metric, i -> tree_size(htre, i), NN_lo_tree, NN_hi_tree, last_tree)
        merge_trees!(htre, NN_lo_tree, NN_hi_tree, NNmindist) # side effect: puts last_tree to NN_hi_tree

        ## The left branch is the tree on the left in the order.
        if NN_l_tree > NN_r_tree
            merges = htre.merges
            merges.mleft[end], merges.mright[end] = merges.mright[end], merges.mleft[end]
        end

        htre.merges.heights[end] = max(htre.merges.heights[end], min_height)

        ## The merged tree is left in `NN_lo_tree` and takes the left position of the two, and `NN_hi_tree` is
        ## overwritten by the last tree, which `merge_trees!` moved into it.
        position_of_tree[NN_lo_tree] = NN_r_pos - 1
        position_of_tree[NN_hi_tree] = position_of_tree[last_tree]
        pop!(position_of_tree)
        position_of_tree[position_of_tree .> NN_r_pos] .-= 1

        ## TODO: This probably isn't optimal either (at minimum, we should be able to avoid the memory allocation).
        tree_in_position = invperm(position_of_tree)
    end
    return htre.merges
end

function hclust_basic(d::AbstractMatrix, metric::ReducibleMetric{T})::HclustMerges{T} where {T <: Real}
    dd = copyto!(Matrix{T}(undef, size(d)...), d)
    htre = HclustTrees{T}(size(d, 1))
    return complete_clustering(dd, htre, metric)
end

function complete_clustering(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    NN = [1]      # nearest neighbors chain of tree indices, init by random tree index
    while ntrees(htre) > 1
        isempty(NN) && push!(NN, 1) # restart NN chain
        # search for a pair of closest clusters,
        # they would be mutual nearest neighbors on top of the NN stack
        NNmindist = typemax(T)
        while true
            ## find NNnext: nearest neighbor of NN[end] (and the next stack top)
            NNnext, NNmindist = nearest_neighbor(dd, NN[end], ntrees(htre))
            @assert NNnext > 0
            if length(NN) > 1 && NNnext == NN[end - 1] # NNnext==NN[end-1] and NN[end] are mutual n.neighbors
                break
            else
                push!(NN, NNnext)
            end
        end
        ## merge NN[end] and its nearest neighbor, i.e., NN[end-1]
        NNlo = pop!(NN)
        NNhi = pop!(NN)
        if NNlo > NNhi
            NNlo, NNhi = NNhi, NNlo
        end

        ## Needed because, for example, minimal distance can actually go down when we merge more trees (if grouped).
        min_height = 0
        for tree_id in (htre.id[NNlo], htre.id[NNhi])
            if tree_id > 0
                min_height = max(min_height, htre.merges.heights[tree_id])
            end
        end

        last_tree = ntrees(htre)
        ## update the distance matrix (while the trees are not merged yet)
        update_distances_upon_merge!(dd, metric, i -> tree_size(htre, i), NNlo, NNhi, last_tree)
        merge_trees!(htre, NNlo, NNhi, NNmindist) # side effect: puts last_tree to NNhi

        htre.merges.heights[end] = max(htre.merges.heights[end], min_height)

        for k in eachindex(NN)
            NNk = NN[k]
            if (NNk == NNlo) || (NNk == NNhi)
                # in case of duplicate distances, NNlo or NNhi may appear in NN
                # several times, if that's detected, restart NN search
                empty!(NN)  # UNTESTED
                break  # UNTESTED
            elseif NNk == last_tree
                ## the last_tree was moved to NNhi slot by merge_trees!()
                # update the NN references to it
                NN[k] = NNhi
            end
        end
        isempty(NN) && push!(NN, 1) # restart NN chain
    end
    return htre.merges
end

function hclust_grouped(
    d::AbstractMatrix,
    groups::AbstractVector{<:AbstractString},
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    dd = copyto!(Matrix{T}(undef, size(d)...), d)
    htre = HclustTrees{T}(size(d, 1))
    unique_groups = unique(groups)
    group_of_tree = zeros(Int, ntrees(htre))
    for (group_index, group) in enumerate(unique_groups)
        group_of_tree[groups .== group] .= group_index
    end
    for group_index in 1:length(unique_groups)
        grouped_clustering(dd, htre, metric, group_of_tree, group_index)  # NOJET
    end
    return complete_clustering(dd, htre, metric)
end

## The key to sort each leaf by, to restore the order of a level after the branches were ordered. A numbered level is
## sorted by its numbers; a named level, or a missing one, is sorted by the position the clustering gave the first leaf
## of each of its entries, which leaves it where it was placed.
function level_sort_key(::Nothing, positions::AbstractVector{<:Integer})::AbstractVector{<:Integer}
    return zeros(Int, length(positions))
end

function level_sort_key(level::AbstractVector{<:Integer}, ::AbstractVector{<:Integer})::AbstractVector{<:Integer}
    return level
end

function level_sort_key(level::AbstractVector, positions::AbstractVector{<:Integer})::AbstractVector{<:Integer}
    first_position_per_value = Dict{eltype(level), Int}()
    for (value, position) in zip(level, positions)
        first_position_per_value[value] = min(get(first_position_per_value, value, position), position)
    end
    return Int[first_position_per_value[value] for value in level]
end

## Cluster by one level of groups, or by two when the entries are also assigned to subgroups nested in these groups.
Base.@nospecializeinfer function grouped_clustering_of(
    @nospecialize(d::AbstractMatrix),
    @nospecialize(groups::AbstractVector),
    ::Nothing,
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    # `hclust_grouped` copies the distances, so it specializes on the distances.
    return Core.invokelatest(hclust_grouped, d, groups, metric)::HclustMerges{T}  # NOFLOSS
end

Base.@nospecializeinfer function grouped_clustering_of(
    @nospecialize(d::AbstractMatrix),
    @nospecialize(groups::AbstractVector),
    @nospecialize(subgroups::AbstractVector),
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    # `hclust_grouped` copies the distances, so it specializes on the distances.
    return Core.invokelatest(hclust_grouped, d, groups, subgroups, metric)::HclustMerges{T}  # NOFLOSS
end

## The dense 1-based index of the level of each entry. A level specified by names is laid out by the clustering, so any
## consistent indexing of it will do; a level specified by numbers is laid out in the order of these numbers.
function level_index_per_entry(level::AbstractVector{<:AbstractString})::Vector{Int}
    index_per_value = Dict(value => index for (index, value) in enumerate(unique(level)))
    return Int[index_per_value[value] for value in level]
end

function level_index_per_entry(level::AbstractVector{<:Integer})::Vector{Int}
    index_per_value = Dict(value => index for (index, value) in enumerate(sort!(unique(level))))
    return Int[index_per_value[value] for value in level]
end

## Merge the trees of one group in the order of their positions; that is, `ordered_clustering` restricted to the trees
## of a single group. Both the group and the position of each tree are maintained as the trees are merged, the same way
## `grouped_clustering` maintains the group of each tree.
function ordered_group_clustering(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
    group_of_tree::Vector{Int},
    position_of_tree::AbstractVector,
    group_index::Int,
)::Nothing where {T <: Real}
    while true
        trees_of_group = findall(==(group_index), group_of_tree)
        length(trees_of_group) <= 1 && break
        sort!(trees_of_group; by = tree -> position_of_tree[tree])

        NNlo = NNhi = 0
        NNmindist = typemax(T)
        for position in 1:(length(trees_of_group) - 1)
            lo_tree, hi_tree = minmax(trees_of_group[position], trees_of_group[position + 1])
            dist = dd[lo_tree, hi_tree]
            if NNlo == 0 || dist < NNmindist
                NNmindist = dist
                NNlo, NNhi = lo_tree, hi_tree
            end
        end

        ## Needed because, for example, minimal distance can actually go down when we merge more trees (if grouped).
        min_height = 0
        for tree_id in (htre.id[NNlo], htre.id[NNhi])
            if tree_id > 0
                min_height = max(min_height, htre.merges.heights[tree_id])
            end
        end

        last_tree = ntrees(htre)
        update_distances_upon_merge!(dd, metric, i -> tree_size(htre, i), NNlo, NNhi, last_tree)
        merge_trees!(htre, NNlo, NNhi, NNmindist)  # side effect: puts last_tree to NNhi
        htre.merges.heights[end] = max(htre.merges.heights[end], min_height)

        ## The merged tree is left in `NNlo` and takes the earlier of the two positions, and `NNhi` is overwritten by
        ## the last tree, which `merge_trees!` moved into it.
        position_of_tree[NNlo] = min(position_of_tree[NNlo], position_of_tree[NNhi])
        group_of_tree[NNhi] = group_of_tree[last_tree]
        position_of_tree[NNhi] = position_of_tree[last_tree]
        pop!(group_of_tree)
        pop!(position_of_tree)
    end
    return nothing
end

## Place the subgroups of each group; named subgroups are placed by the clustering, numbered ones in the order of their
## numbers.
Base.@nospecializeinfer function place_subgroups(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
    ::AbstractVector{<:AbstractString},
    group_index_of_tree::Vector{Int},
    @nospecialize(_subgroup_of_tree::AbstractVector),  # NOLINT
    n_groups::Integer,
)::Nothing where {T <: Real}
    for group_index in 1:n_groups
        grouped_clustering(dd, htre, metric, group_index_of_tree, group_index)
    end
    return nothing
end

function place_subgroups(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
    ::AbstractVector{<:Integer},
    group_index_of_tree::Vector{Int},
    subgroup_of_tree::AbstractVector,
    n_groups::Integer,
)::Nothing where {T <: Real}
    for group_index in 1:n_groups
        ordered_group_clustering(dd, htre, metric, group_index_of_tree, subgroup_of_tree, group_index)
    end
    return nothing
end

## Cluster within each subgroup, then place the subgroups of each group, leaving one tree per group. The `htre` trees
## and the returned group of each of them are left for the caller to place the groups themselves.
function collapse_subgroups(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
    groups::AbstractVector,
    subgroups::AbstractVector{S},
)::Vector{Int} where {T <: Real, S}
    group_index_per_entry = level_index_per_entry(groups)
    n_groups = maximum(group_index_per_entry)

    # A subgroup is nested in its group, so the same subgroup of two different groups is two different subgroups; the
    # identity of a subgroup is therefore its (group, subgroup) pair. This means the subgroups need not be unique - a
    # group may well number its own subgroups 1, 2, 3 just like the next group does.
    pair_per_entry = collect(zip(group_index_per_entry, subgroups))
    index_per_pair = Dict(pair => index for (index, pair) in enumerate(unique(pair_per_entry)))
    subgroup_index_per_entry = Int[index_per_pair[pair] for pair in pair_per_entry]
    n_subgroups = length(index_per_pair)

    group_index_per_subgroup = Vector{Int}(undef, n_subgroups)
    subgroup_per_subgroup = Vector{S}(undef, n_subgroups)
    for (pair, index) in index_per_pair
        group_index_per_subgroup[index] = pair[1]
        subgroup_per_subgroup[index] = pair[2]
    end

    # Collapse each subgroup into a single tree. This maintains the subgroup of each tree, so when it is done there is
    # exactly one tree per subgroup.
    subgroup_index_of_tree = subgroup_index_per_entry
    for subgroup_index in 1:n_subgroups
        grouped_clustering(dd, htre, metric, subgroup_index_of_tree, subgroup_index)
    end

    # Collapse the trees of the subgroups of each group into a single tree, the same way. Numbered subgroups are placed
    # by their own numbers, which are only compared within a group.
    group_index_of_tree = Int[group_index_per_subgroup[subgroup_index] for subgroup_index in subgroup_index_of_tree]
    subgroup_of_tree = S[subgroup_per_subgroup[subgroup_index] for subgroup_index in subgroup_index_of_tree]
    place_subgroups(dd, htre, metric, subgroups, group_index_of_tree, subgroup_of_tree, n_groups)

    return group_index_of_tree
end

## Named groups are placed by the clustering, and numbered groups in the order of their numbers, regardless of how the
## subgroups nested in them are placed. Numbering both levels therefore lays the entries out in the order of their
## (group, subgroup) pair.
Base.@nospecializeinfer function hclust_grouped(
    d::AbstractMatrix,
    @nospecialize(groups::AbstractVector{<:AbstractString}),
    @nospecialize(subgroups::AbstractVector),
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    dd = copyto!(Matrix{T}(undef, size(d)...), d)
    htre = HclustTrees{T}(size(d, 1))
    # `collapse_subgroups` reads each group and each subgroup, so it specializes on them.
    Core.invokelatest(collapse_subgroups, dd, htre, metric, groups, subgroups)::Vector{Int}  # NOFLOSS
    return complete_clustering(dd, htre, metric)
end

Base.@nospecializeinfer function hclust_grouped(
    d::AbstractMatrix,
    @nospecialize(groups::AbstractVector{<:Integer}),
    @nospecialize(subgroups::AbstractVector),
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    dd = copyto!(Matrix{T}(undef, size(d)...), d)
    htre = HclustTrees{T}(size(d, 1))
    # `collapse_subgroups` reads each group and each subgroup, so it specializes on them.
    position_of_tree = Core.invokelatest(  # NOFLOSS
        collapse_subgroups,
        dd,
        htre,
        metric,
        groups,
        subgroups,
    )::Vector{Int}
    return ordered_clustering(dd, htre, metric, invperm(position_of_tree), position_of_tree)
end

Base.@nospecializeinfer function hclust_grouped(
    d::AbstractMatrix,
    @nospecialize(groups::AbstractVector{<:Integer}),
    metric::ReducibleMetric{T},
)::HclustMerges{T} where {T <: Real}
    dd = copyto!(Matrix{T}(undef, size(d)...), d)
    htre = HclustTrees{T}(size(d, 1))
    # `level_index_per_entry` reads each group, so it specializes on the groups.
    group_of_tree = Core.invokelatest(level_index_per_entry, groups)::Vector{Int}  # NOFLOSS
    n_groups = maximum(group_of_tree)
    for group_index in 1:n_groups
        grouped_clustering(dd, htre, metric, group_of_tree, group_index)
    end

    position_of_tree = group_of_tree
    tree_in_position = invperm(position_of_tree)

    return ordered_clustering(dd, htre, metric, tree_in_position, position_of_tree)
end

function group_nearest_neighbor(d::AbstractMatrix, i::Integer, N::Integer, group_of_tree::Vector{Int})  # UNTESTED
    (N <= 1) && return 0, NaN

    NNi = 0
    NNdist = 0
    group = group_of_tree[i]

    @inbounds for j in 1:length(group_of_tree)
        @inbounds if j != i && group_of_tree[j] == group
            @inbounds dist = d[min(j, i), max(j, i)]
            if NNi == 0 || NNdist > dist
                NNi = j
                NNdist = dist
            end
        end
    end

    @assert NNi != 0
    return NNi, NNdist
end

function grouped_clustering(
    dd::AbstractMatrix,
    htre::HclustTrees{T},
    metric::ReducibleMetric{T},
    group_of_tree::Vector{Int},
    group_index::Int,
)::Nothing where {T <: Real}
    NN = Int[]      # nearest neighbors chain of tree indices, init by random tree index
    n_group_trees = sum(group_of_tree .== group_index)
    while n_group_trees > 1
        isempty(NN) && push!(NN, findfirst(group_of_tree .== group_index)) # restart NN chain
        # search for a pair of closest clusters,
        # they would be mutual nearest neighbors on top of the NN stack
        NNmindist = typemax(T)
        while true
            ## find NNnext: nearest neighbor of NN[end] (and the next stack top)
            NNnext, NNmindist = group_nearest_neighbor(dd, NN[end], ntrees(htre), group_of_tree)
            @assert NNnext > 0
            if length(NN) > 1 && NNnext == NN[end - 1] # NNnext==NN[end-1] and NN[end] are mutual n.neighbors
                break
            else
                push!(NN, NNnext)
            end
        end
        ## merge NN[end] and its nearest neighbor, i.e., NN[end-1]
        NNlo = pop!(NN)
        NNhi = pop!(NN)
        if NNlo > NNhi
            NNlo, NNhi = NNhi, NNlo
        end
        ## Needed because, for example, minimal distance can actually go down when we merge more trees (if grouped).
        ## Without this the merges would not be sorted by height, and `orderbranches_r!` would place a merge before
        ## the merges it is made of.
        min_height = 0
        for tree_id in (htre.id[NNlo], htre.id[NNhi])
            if tree_id > 0
                min_height = max(min_height, htre.merges.heights[tree_id])
            end
        end

        last_tree = ntrees(htre)
        ## update the distance matrix (while the trees are not merged yet)
        update_distances_upon_merge!(dd, metric, i -> tree_size(htre, i), NNlo, NNhi, last_tree)
        merge_trees!(htre, NNlo, NNhi, NNmindist) # side effect: puts last_tree to NNhi
        htre.merges.heights[end] = max(htre.merges.heights[end], min_height)
        group_of_tree[NNhi] = group_of_tree[last_tree]
        pop!(group_of_tree)
        n_group_trees -= 1
        for k in eachindex(NN)
            NNk = NN[k]
            if (NNk == NNlo) || (NNk == NNhi)
                # in case of duplicate distances, NNlo or NNhi may appear in NN
                # several times, if that's detected, restart NN search
                empty!(NN)  # UNTESTED
                break  # UNTESTED
            elseif NNk == last_tree
                ## the last_tree was moved to NNhi slot by merge_trees!()
                # update the NN references to it
                NN[k] = NNhi
            end
        end
    end
    return nothing
end

"""
    ehclust(d::AbstractMatrix; [linkage], [uplo], [branchorder], [order], [groups], [subgroups]) -> Hclust

Enhanced [hclust](https://github.com/JuliaStats/Clustering.jl/blob/master/src/hclust.jl).
This is similar to `hclust` with the following extensions:

  - If `branchorder` is a vector of `Real` numbers, one per leaf, then we reorder the branches so that each leaf
    position would be as close as possible to its `branchorder` value. Technically we compute a center of gravity for
    each node and reorder the tree such that that at each branch, the left sub-tree center of gravity is to the left
    (lower than) the center of gravity of the right sub-tree.
  - If `order` is specified, it must be a permutation of the 1:N leaf indices. This will be the final order of the
    result; that is, we constrain the tree so that each node covers a continuous range of leaves (by this order). If you
    specify an explicit `branchorder`, this will rotate some nodes so the result will no longer be in the specified
    order, but the tree is still constrained as above.
  - If `branchorder` is `:gruvaeus_wainer`, then we reorder the branches by the Gruvaeus and Wainer method
    (as R's `gclus::reorder.hclust` does). Each merge places its two sub-trees so that their nearest end leaves are next
    to each other. This is a greedy heuristic, not the optimal leaf ordering of Bar-Joseph et al. The branches start in
    the order of `:r`, so the result depends only on the tree. Numbered `groups` or `subgroups` keep the order of their
    numbers. A merge whose two sub-trees the numbers order (e.g. two numbered subgroups) keeps them in that order. A
    merge whose sub-trees no numbers order (e.g. two named groups) may also swap them. Flipping a sub-tree reverses the
    order at each merge in it, except where the numbers order the merged sub-trees.
  - If `branchorder` is `:banded_anti_robinson`, then we start with the `:gruvaeus_wainer` order and improve it by the
    banded anti-Robinson method of Earle and Hurley ("Advances in dendrogram seriation for application to
    visualization", Journal of Computational and Graphical Statistics, 2015,
    [doi:10.1080/10618600.2013.874295](https://doi.org/10.1080/10618600.2013.874295)), as R's `DendSer` package does.
    This flips and swaps sub-trees to lower a weighted sum of the distances between leaves up to a fifth of the leaves
    apart. The closer two leaves are placed, the more weight their distance gets. Numbered `groups` or `subgroups` keep
    the order of their numbers, as for `:gruvaeus_wainer`. This is slower than `:gruvaeus_wainer`.
  - If `groups` is a vector of strings, then we first cluster all the entries for each group together, then combine the
    results. This is mutually exclusive with specifying an `order`.
  - If `groups` is a vector of integers, they need not be consecutive. We again cluster each group separately, and then
    cluster the groups enforcing them to be in ascending order. Applying `branchorder` in this case will only
    reorder branches inside each group, preserving the ascending order between the groups.
  - If `subgroups` is also specified (it requires `groups`), then each group is clustered by its subgroups the same way.
    Named subgroups are placed by the clustering, and numbered ones in ascending order inside their group. A subgroup
    is nested in its group, so the same name or number in two groups is two different subgroups.

The `groups` and `order` parameters are mutually exclusive.

```jldoctest
using Test
using Clustering
using Distances

data = rand(4, 10)
distances = pairwise(Euclidean(), data; dims = 2)
result = hclust(distances)
eresult = ehclust(distances)
@test result.order == eresult.order

result = hclust(distances; linkage = :ward)
eresult = ehclust(distances; linkage = :ward)
@test result.order == eresult.order

println("OK")

# output

OK
```

```jldoctest
using Test
using Distances

data = rand(4, 10)
distances = pairwise(Euclidean(), data; dims = 2)
positions = rand(10)
result = ehclust(distances; branchorder = positions)
merges_data = Vector{Tuple{Int, Float64}}(undef, 9)
for merge_index in 1:9
    left = result.merges[merge_index, 1]
    if left < 0
        left_size = 1
        left_center = positions[-left]
    else
        left_size, left_center = merges_data[left]
    end

    right = result.merges[merge_index, 2]
    if right < 0
        right_size = 1
        right_center = positions[-right]
    else
        right_size, right_center = merges_data[right]
    end

    @test left_center <= right_center
    merged_size = left_size + right_size
    merged_center = (left_center * left_size + right_center * right_size) / merged_size
    merges_data[merge_index] = (merged_size, merged_center)
end

println("OK")

# output

OK
```

```jldoctest
using Test
using Distances
using Random

data = rand(4, 10)
distances = pairwise(Euclidean(), data; dims = 2)
order = collect(1:10)
shuffle!(order)
result = ehclust(distances; order)
@test result.order == order
result = ehclust(distances; branchorder = :r, order)
@test result.order != order

println("OK")

# output

OK
```

```jldoctest
using Test
using Distances
using Random

data = rand(4, 10)
distances = pairwise(Euclidean(), data; dims = 2)
groups = ["A", "B"][rand(1:2, 10)]
result = ehclust(distances; groups)
a_indices = findall(groups[result.order] .== "A")
b_indices = findall(groups[result.order] .== "B")
@assert maximum(a_indices) < minimum(b_indices) || maximum(b_indices) < minimum(a_indices)

println("OK")

# output

OK
```

```jldoctest
using Test
using Distances
using Random

data = rand(4, 10)
distances = pairwise(Euclidean(), data; dims = 2)

groups = rand(1:2, 10)
result = ehclust(distances; groups)
one_indices = findall(groups[result.order] .== 1)
two_indices = findall(groups[result.order] .== 2)
@assert maximum(one_indices) < minimum(two_indices)

groups = 3 .- groups
result = ehclust(distances; groups)
one_indices = findall(groups[result.order] .== 1)
two_indices = findall(groups[result.order] .== 2)
@assert maximum(one_indices) < minimum(two_indices)

bresult = ehclust(distances; branchorder = :r, groups)
@assert bresult.order != result.order
one_indices = findall(groups[bresult.order] .== 1)
two_indices = findall(groups[bresult.order] .== 2)
@assert maximum(one_indices) < minimum(two_indices)

println("OK")

# output

OK
```
"""
function ehclust(
    d::AbstractMatrix;
    linkage::Symbol = :single,
    uplo::Union{Symbol, Nothing} = nothing,
    branchorder::Union{Symbol, AbstractVector{<:Real}, Nothing} = nothing,
    order::Union{AbstractVector{<:Integer}, Nothing} = nothing,
    groups::Union{AbstractVector{<:AbstractString}, AbstractVector{<:Integer}, Nothing} = nothing,
    subgroups::Union{AbstractVector{<:AbstractString}, AbstractVector{<:Integer}, Nothing} = nothing,
)::Hclust
    if uplo !== nothing
        sd = Symmetric(d, uplo) # use upper/lower part of d  # UNTESTED
    else
        assertdistancematrix(d)
        sd = d
    end
    given_distances = sd

    if order !== nothing
        @assert length(order) == size(d, 1)
    end

    if groups !== nothing
        @assert length(groups) == size(d, 1)
    end

    if subgroups !== nothing
        @assert length(subgroups) == size(d, 1)
        @assert groups !== nothing "specified subgroups without groups"
    end

    @assert order === nothing || groups === nothing

    if linkage == :single
        if order !== nothing
            hmer = hclust_ordered(sd, order, MinimalDistance(sd))
        elseif groups !== nothing
            hmer = grouped_clustering_of(sd, groups, subgroups, MinimalDistance(sd))
        else
            hmer = hclust_minimum(sd)
        end

    elseif linkage == :complete
        if order !== nothing  # UNTESTED
            hmer = hclust_ordered(sd, order, MaximumDistance(sd))  # UNTESTED
        elseif groups !== nothing  # UNTESTED
            hmer = grouped_clustering_of(sd, groups, subgroups, MaximumDistance(sd))  # UNTESTED
        else
            hmer = hclust_basic(sd, MaximumDistance(sd))  # UNTESTED
        end

    elseif linkage == :average
        if order !== nothing
            hmer = hclust_ordered(sd, order, UnclampedAverageDistance(sd))  # UNTESTED
        elseif groups !== nothing
            hmer = grouped_clustering_of(sd, groups, subgroups, UnclampedAverageDistance(sd))
        else
            hmer = hclust_basic(sd, UnclampedAverageDistance(sd))
        end

    elseif linkage == :ward_presquared
        if order !== nothing
            hmer = hclust_ordered(sd, order, UnclampedWardDistance(sd))
        elseif groups !== nothing
            hmer = grouped_clustering_of(sd, groups, subgroups, UnclampedWardDistance(sd))
        else
            hmer = hclust_basic(sd, UnclampedWardDistance(sd))  # UNTESTED
        end

    elseif linkage == :ward
        sd = abs2.(sd)
        if order !== nothing
            hmer = hclust_ordered(sd, order, UnclampedWardDistance(sd))  # UNTESTED
        elseif groups !== nothing
            hmer = grouped_clustering_of(sd, groups, subgroups, UnclampedWardDistance(sd))
        else
            hmer = hclust_basic(sd, UnclampedWardDistance(sd))
        end
        hmer.heights .= sqrt.(hmer.heights)

    else
        throw(ArgumentError("Unsupported cluster linkage $linkage"))  # UNTESTED
    end

    if branchorder === nothing && order === nothing && !(groups isa AbstractVector{<:Integer})
        branchorder = :r
    end

    is_gruvaeus_wainer = branchorder == :gruvaeus_wainer || branchorder == :banded_anti_robinson
    if is_gruvaeus_wainer || branchorder == :r
        orderbranches_r!(hmer)
    elseif branchorder isa AbstractVector{<:Real}
        @assert length(branchorder) == size(d, 1)
        orderbranches_bypositions!(hmer, branchorder)
    elseif branchorder !== nothing
        throw(ArgumentError("Unsupported branchorder=$branchorder method"))  # UNTESTED
    end

    ## Ordering the branches may flip a whole sub-tree, which undoes the order of a numbered level; restore it by
    ## sorting the leaves by their level(s) and their current position. A named level is left wherever the clustering
    ## placed it, which is the position of the first of its leaves.
    if groups isa AbstractVector{<:Integer} || subgroups isa AbstractVector{<:Integer}
        positions = hclust_perm(hmer)
        groups_key = level_sort_key(groups, positions)
        if subgroups isa AbstractVector{<:AbstractString}
            ## A subgroup is nested in its group, so the same name in two groups is two different subgroups.
            subgroups_key = level_sort_key(collect(zip(groups, subgroups)), positions)
        else
            subgroups_key = level_sort_key(subgroups, positions)
        end
        level_order = sortperm(collect(zip(groups_key, subgroups_key, positions)))
        orderbranches_bypositions!(hmer, invperm(level_order))
    end

    ## The Gruvaeus and Wainer method keeps the order of the numbered levels, so it comes after restoring it. The banded
    ## anti-Robinson cost adds distances, so it uses them as given, and not squared for Ward linkage.
    if is_gruvaeus_wainer
        levels = numbered_levels(groups, subgroups)
        orderbranches_gruvaeus_wainer!(hmer, sd, levels)
        if branchorder == :banded_anti_robinson
            orderbranches_banded_anti_robinson!(hmer, given_distances, levels)
        end
    end

    return Hclust(hmer, linkage)
end

end
