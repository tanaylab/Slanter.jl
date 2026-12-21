using Clustering
using Distances
using Documenter
using Random
using Slanter
using Test

Random.seed!(123456)

@testset "doctests" begin
    DocMeta.setdocmeta!(Slanter, :DocTestSetup, :(using Slanter); recursive = true)
    return doctest(Slanter; manual = false)
end

function compute_moment(matrix::AbstractMatrix{<:Real})::AbstractFloat
    n_rows, n_cols = size(matrix)
    row_indices = collect(1:n_rows)
    col_indices = collect(1:n_cols)
    row_indices_matrix = repeat(row_indices, 1, n_cols)
    col_indices_matrix = transpose(repeat(col_indices, 1, n_rows))
    rows_per_col = n_rows / n_cols
    cols_per_row = n_cols / n_rows
    ideal_row_indices_matrix = col_indices_matrix .* rows_per_col
    ideal_col_indices_matrix = row_indices_matrix .* cols_per_row
    row_distance_matrix = row_indices_matrix .- ideal_row_indices_matrix
    col_distance_matrix = col_indices_matrix .- ideal_col_indices_matrix
    distance_matrix = sqrt.(row_distance_matrix .^ 2 .+ col_indices_matrix .^ 2)
    return sum(matrix .* distance_matrix)
end

@testset "reorder_rectangle" begin
    raw_data = rand(10, 20)
    raw_moment = compute_moment(raw_data)
    slanted_data = slanted_reorder(raw_data)
    slanted_moment = compute_moment(slanted_data)
    println("slanted_moment: $(slanted_moment)")
    println("raw_moment: $(raw_moment)")
    @test slanted_moment < raw_moment
end

@testset "reorder_square" begin
    raw_data = rand(10, 10)
    raw_moment = compute_moment(raw_data)
    slanted_data = slanted_reorder(raw_data)
    slanted_moment = compute_moment(slanted_data)
    same_data = slanted_reorder(raw_data; same_order = true)
    same_moment = compute_moment(slanted_data)
    println("slanted_moment: $(slanted_moment)")
    println("same_moment: $(slanted_moment)")
    println("raw_moment: $(raw_moment)")
    @test slanted_moment <= same_moment < raw_moment
end

@testset "slanted_orders_exact" begin
    # The orders SomeGraphs.js's slant computes for the same data.
    mirrored = [1.0 8.0 3.0 8.0 1.0; 6.0 5.0 3.0 0.0 7.0; 0.0 2.0 3.0 3.0 2.0; 5.0 10.0 3.0 6.0 8.0]
    @test slanted_orders(mirrored) == ([2, 4, 3, 1], [1, 5, 3, 2, 4])

    both = [4.0 0.0 6.0 0.0 4.0; 9.0 8.0 6.0 3.0 10.0; 3.0 5.0 6.0 6.0 5.0; 8.0 2.0 6.0 9.0 0.0]
    @test slanted_orders(both) == ([2, 1, 3, 4], [5, 2, 1, 3, 4])

    same = [
        9.0 5.0 0.0 5.0 9.0
        3.0 2.0 0.0 8.0 4.0
        8.0 10.0 0.0 0.0 10.0
        2.0 7.0 0.0 3.0 5.0
        7.0 4.0 0.0 6.0 0.0
    ]
    @test slanted_orders(same; same_order = true) == ([3, 1, 5, 2, 4], [3, 1, 5, 2, 4])
end

@testset "slanted_orders_negative" begin
    data = [1.0 -2.0; 3.0 4.0]
    @test_throws ArgumentError slanted_orders(data; squared_order = false)
    @test sort(slanted_orders(data)[1]) == [1, 2]
end

## The distinct labels of the entries, in the order they appear in, which has one entry per label if (and only if) each
## label covers a contiguous range of the order.
function labels_in_order(order::AbstractVector{<:Integer}, label_per_entry::AbstractVector)::Vector
    labels = label_per_entry[order]
    return labels[[true; labels[2:end] .!= labels[1:(end - 1)]]]
end

@testset "grouped_subgroups" begin
    # Two entries in each of six subgroups, three subgroups in each of two groups. The entries of the different
    # subgroups are identical, so clustering them without the groups interleaves the subgroups completely.
    n_subgroups = 6
    n_groups = 2
    values = reshape([Float64(1 + (index - 1) % 2) + 0.01 * rand() for index in 1:(2 * n_subgroups)], 1, :)
    distances = pairwise(Euclidean(), values; dims = 2)

    # The subgroups are numbered in the opposite order of their groups - the first group holds the last subgroups - so
    # that ordering by the subgroups alone would give the wrong answer, and only ordering by the (group, subgroup) pair
    # gives the right one.
    numbered_subgroups = repeat(1:n_subgroups; inner = 2)
    numbered_groups = [subgroup <= 3 ? 2 : 1 for subgroup in numbered_subgroups]
    named_subgroups = ["S$(index)" for index in numbered_subgroups]
    named_groups = ["G$(index)" for index in numbered_groups]

    group_index_per_subgroup = zeros(Int, n_subgroups)
    for (group_index, subgroup_index) in zip(numbered_groups, numbered_subgroups)
        group_index_per_subgroup[subgroup_index] = group_index
    end

    # Without the groups, the subgroups are indeed interleaved, so the tests below are not vacuous.
    @test length(labels_in_order(ehclust(distances).order, numbered_subgroups)) > n_subgroups

    for (groups_name, groups) in (("named", named_groups), ("numbered", numbered_groups)),
        (subgroups_name, subgroups) in (("named", named_subgroups), ("numbered", numbered_subgroups))

        order = ehclust(distances; groups, subgroups).order
        println("$(groups_name) groups, $(subgroups_name) subgroups: $(order)")

        # Each group, and each subgroup, covers a contiguous range of the order.
        @test length(labels_in_order(order, numbered_groups)) == n_groups
        @test length(labels_in_order(order, numbered_subgroups)) == n_subgroups

        # A numbered level is laid out in the order of its numbers; a named one is laid out by the clustering.
        if groups_name == "numbered"
            @test labels_in_order(order, numbered_groups) == collect(1:n_groups)
        end
        if subgroups_name == "numbered"
            for group_index in 1:n_groups
                subgroups_of_group = filter(
                    subgroup -> group_index_per_subgroup[subgroup] == group_index,
                    labels_in_order(order, numbered_subgroups),
                )
                @test issorted(subgroups_of_group)
            end
        end
    end

    @test_throws AssertionError ehclust(distances; subgroups = named_subgroups)
    # A subgroup is nested in its group, so each group may name its own subgroups the same way; these are then two
    # different subgroups rather than one subgroup spanning both groups.
    reused_subgroups = repeat(["A", "B", "C"]; inner = 2, outer = 2)
    order = ehclust(distances; groups = numbered_groups, subgroups = reused_subgroups).order
    @test length(labels_in_order(order, numbered_groups)) == n_groups
    @test length(labels_in_order(order, numbered_subgroups)) == n_subgroups
    @test length(labels_in_order(order, reused_subgroups)) == n_subgroups

    # Numbered groups need not be consecutive; they are still laid out in the order of their numbers.
    sparse_groups = [group == 1 ? 7 : 44 for group in numbered_groups]
    for subgroups in (nothing, numbered_subgroups)
        order = ehclust(distances; groups = sparse_groups, subgroups).order
        @test labels_in_order(order, sparse_groups) == [7, 44]
    end
end

@testset "reorder_hclust" begin
    n_rows = 10
    n_cols = 20
    raw_data = rand(10, 20)

    rows_distances = pairwise(Euclidean(), raw_data; dims = 1)
    @assert size(rows_distances) == (10, 10)

    cols_distances = pairwise(Euclidean(), raw_data; dims = 2)
    @assert size(cols_distances) == (20, 20)

    rows_hclust = hclust(rows_distances)
    cols_hclust = hclust(cols_distances)

    hclust_data = raw_data[rows_hclust.order, cols_hclust.order]
    hclust_moment = compute_moment(hclust_data)

    rows_order, cols_order = slanted_orders(hclust_data)
    @assert length(rows_order) == n_rows
    @assert length(cols_order) == n_cols

    rows_reorder = reorder_hclust(rows_hclust; order = rows_order).order
    cols_reorder = reorder_hclust(cols_hclust; order = cols_order).order

    rclust_data = hclust_data[rows_reorder, cols_reorder]
    rclust_moment = compute_moment(rclust_data)

    println("rclust_moment: $(rclust_moment)")
    println("hclust_moment: $(hclust_moment)")

    @test rclust_moment < hclust_moment
end

# The leaves of a tree from its root, left subtree first, which is what the order of a valid tree must be.
function walked_leaves(clusters::Hclust)::Vector{Int}
    function leaves(node::Integer)::Vector{Int}
        if node < 0
            return [-node]
        else
            return vcat(leaves(clusters.merges[node, 1]), leaves(clusters.merges[node, 2]))
        end
    end
    return leaves(size(clusters.merges, 1))
end

@testset "reorder_hclust!copy" begin
    distances = [
        0.0 1.0 5.0 6.0
        1.0 0.0 5.0 6.0
        5.0 5.0 0.0 1.0
        6.0 6.0 1.0 0.0
    ]
    clusters = hclust(distances; linkage = :average)
    merges = copy(clusters.merges)
    heights = copy(clusters.heights)
    order = copy(clusters.order)

    reordered = reorder_hclust(clusters; order = [4, 3, 2, 1])

    # The input is left as it was.
    @test clusters.merges == merges
    @test clusters.heights == heights
    @test clusters.order == order

    # The result is an independent, valid tree.
    @test reordered.merges !== clusters.merges
    @test reordered.heights !== clusters.heights
    @test reordered.order == walked_leaves(reordered)
    @test reordered.order == [4, 3, 2, 1]
    @test reordered.heights == heights
    @test reordered.linkage == clusters.linkage
end

@testset "reorder_hclust!single" begin
    clusters = hclust(zeros(1, 1))
    reordered = reorder_hclust(clusters; order = [1])
    @test reordered.order == [1]
    @test size(reordered.merges, 1) == 0
end

## The squared distances between points on a line, for the exact Ward heights of `:ward_presquared`: merging clusters
## of sizes `m` and `n` whose centers are `c` apart gives the height `2 * m * n / (m + n) * c^2`.
function squared_distances(points::AbstractVector{<:Real})::Matrix{Float64}
    return Float64[(left - right)^2 for left in points, right in points]
end

@testset "grouped_exact_heights" begin
    # Group A forces 0 and 10 together. The point 5 of group B sits at their center, so the merged tree is at 0 from
    # it, closer than either of its points. The final merge with 20 is then at 2 * 3 * 1 / 4 * 15^2.
    clusters = ehclust(squared_distances([0, 10, 5, 20]); linkage = :ward_presquared, groups = ["A", "A", "B", "C"])
    @test isapprox(clusters.heights, [100, 100, 337.5])

    # Average linkage on the plain distances: 0 and 10 merge at 10, the point 5 joins them at 5 (raised to 10, the
    # height of the tree it joins), and 20 joins all three at the mean of 20, 10 and 15.
    points = [0, 10, 5, 20]
    distances = Float64[abs(left - right) for left in points, right in points]
    clusters = ehclust(distances; linkage = :average, groups = ["A", "A", "B", "C"])
    @test isapprox(clusters.heights, [10, 10, 15])
end

@testset "ordered_exact_merges" begin
    # In the order [3, 1, 2, 4], the adjacent leaves 3 and 1 merge first (at 1), then 2 and 4 (at 4), then the two
    # trees, whose centers are 0.5 and 11, at 2 * 2 * 2 / 4 * 10.5^2.
    clusters = ehclust(squared_distances([1, 10, 0, 12]); linkage = :ward_presquared, order = [3, 1, 2, 4])
    @test clusters.order == [3, 1, 2, 4]
    @test Set(clusters.merges[1, :]) == Set([-3, -1])
    @test Set(clusters.merges[2, :]) == Set([-2, -4])
    @test isapprox(clusters.heights, [1, 4, 220.5])
end

@testset "gruvaeus_wainer" begin
    # The tree is (((1, 2), 3), 4), and `:r` places each leaf before the sub-tree it is merged with. Leaf 1 is nearer to
    # 3 than leaf 2 is, so placing 3 keeps (1, 2) as is, giving (3, 1, 2). Placing 4 then compares its distances to the
    # ends of that sub-tree, 3 and 2, and keeps it as is.
    points = [0 1 -1.5 -0.5; 0 0 0 5]
    clusters = ehclust(pairwise(Euclidean(), points; dims = 2); linkage = :ward, branchorder = :gruvaeus_wainer)
    @test clusters.order == [4, 3, 1, 2]
    @test clusters.order == walked_leaves(clusters)

    # The tree is ((1, 2), (3, 4)). The nearest ends of its sub-trees are 2 and the leaf of (3, 4) at 10. Each of these
    # cases flips (3, 4) if the clustering placed its other leaf first.
    for (points, order) in (([0 1 11 10], [1, 2, 4, 3]), ([0 1 10 11], [1, 2, 3, 4]))
        clusters = ehclust(pairwise(Euclidean(), points; dims = 2); branchorder = :gruvaeus_wainer)
        @test clusters.order == order
        @test clusters.order == walked_leaves(clusters)
    end

    # The tree is ((1, 2), (3, 4)), and (3, 4) is the lower merge, so it starts on the left, as `:r` places it. The
    # nearest ends of the sub-trees are 3 and 2, so the order is reversed. The clustering merges (1, 2) first, so
    # starting from its own order would give (1, 2, 3, 4) instead.
    clusters = ehclust(pairwise(Euclidean(), [0 2 10 11]; dims = 2); branchorder = :gruvaeus_wainer)
    @test clusters.order == [4, 3, 2, 1]
    @test clusters.order == walked_leaves(clusters)

    # A single leaf has no merges to order.
    @test ehclust(zeros(1, 1); branchorder = :gruvaeus_wainer).order == [1]
end

@testset "gruvaeus_wainer_numbered_levels" begin
    # Two named groups, each with the numbered subgroups 1 to 3 of one leaf each, so the order inside each group is
    # fixed, and flipping a group keeps it. The groups may be swapped. In the first case the nearest fixed end leaves
    # are the 3rd of B (at 10) and the 1st of A (at 2), so B comes first. In the second case they are the 3rd of A (at
    # 2) and the 1st of B (at 10), so A comes first.
    groups = ["A", "A", "A", "B", "B", "B"]
    subgroups = [1, 2, 3, 1, 2, 3]
    for (points, order) in (([2 1 0 12 11 10], [4, 5, 6, 1, 2, 3]), ([0 1 2 10 11 12], [1, 2, 3, 4, 5, 6]))
        clusters = ehclust(pairwise(Euclidean(), points; dims = 2); branchorder = :gruvaeus_wainer, groups, subgroups)
        @test clusters.order == order
        @test clusters.order == walked_leaves(clusters)
    end

    # Three named groups X (leaves 1, 2), Y (3, 4) and Z (5, 6), each with the numbered subgroups 1 and 2 of one leaf
    # each. X and Y merge first, placed as X, Y since 2 is nearest to 3. Then the only near pair is 2 and 5, the end of
    # X and the start of Z. Flipping the sub-tree of X and Y reverses the order of the groups but keeps the order inside
    # each group, which brings X next to Z.
    distances = [first_leaf == second_leaf ? 0.0 : 10.0 for first_leaf in 1:6, second_leaf in 1:6]
    for (first_leaf, second_leaf, distance) in ((1, 2, 1), (3, 4, 1), (5, 6, 1), (2, 3, 2), (1, 4, 5), (2, 5, 3))
        distances[first_leaf, second_leaf] = distances[second_leaf, first_leaf] = distance
    end
    clusters = ehclust(
        distances;
        branchorder = :gruvaeus_wainer,
        groups = ["X", "X", "Y", "Y", "Z", "Z"],
        subgroups = [1, 2, 1, 2, 1, 2],
    )
    @test clusters.order == [3, 4, 1, 2, 5, 6]
    @test clusters.order == walked_leaves(clusters)

    # Two numbered groups of two leaves each. Their order is fixed, but each group may be flipped, so the nearest end
    # leaves (at 0 and -1) are next to each other.
    clusters =
        ehclust(pairwise(Euclidean(), [0 10 -1 20]; dims = 2); branchorder = :gruvaeus_wainer, groups = [1, 1, 2, 2])
    @test clusters.order == [2, 1, 3, 4]
    @test clusters.order == walked_leaves(clusters)

    # Named groups fix no order, so each group may be flipped, and the nearest end leaves (at 0 and -1) are next to each
    # other.
    distances = pairwise(Euclidean(), [0 10 -1 20]; dims = 2)
    clusters = ehclust(distances; branchorder = :gruvaeus_wainer, groups = ["A", "A", "B", "B"])
    @test clusters.order == [2, 1, 3, 4]
    @test clusters.order == walked_leaves(clusters)
end

# Points in 3 dimensions which don't depend on the random number generator.
function fixed_points(n_points::Integer)::Matrix{Float64}
    indices = 1:n_points
    return Matrix(hcat(sin.(indices), cos.(1.3 .* indices), sin.(0.37 .* indices .^ 2))')
end

# The banded anti-Robinson cost of an order, as R's `DendSer::costBAR` computes it.
function banded_anti_robinson_cost(distances::AbstractMatrix, order::AbstractVector{<:Integer})::Float64
    n_leaves = length(order)
    band = max(2, div(n_leaves, 5))
    cost = 0.0
    for second_position in 2:n_leaves, first_position in max(1, second_position - band):(second_position - 1)
        cost +=
            (band + 1 - (second_position - first_position)) * distances[order[first_position], order[second_position]]
    end
    return cost
end

@testset "banded_anti_robinson" begin
    # The order R's `DendSer(tree, distances, cost = costBAR, GW = FALSE)` gives, where the tree is the
    # `:gruvaeus_wainer` one. With fewer than 300 leaves, each merge tries 7 moves.
    distances = pairwise(Euclidean(), fixed_points(60); dims = 2)
    clusters = ehclust(distances; linkage = :average, branchorder = :banded_anti_robinson)
    @test clusters.order == [
        #! format: off
        25, 54, 48, 43, 10, 24, 29, 5, 4, 30, 49, 23, 11, 18, 35, 6, 47, 16, 50, 55,
        36, 17, 12, 60, 41, 22, 3, 42, 37, 31, 56, 7, 46, 27, 26, 8, 21, 13, 9, 59,
        20, 14, 39, 44, 38, 34, 53, 58, 1, 33, 15, 19, 28, 57, 52, 40, 45, 32, 51, 2,
        #! format: on
    ]
    @test clusters.order == walked_leaves(clusters)

    # The same with 300 leaves, where each merge tries 2 moves. `DendSer` also mirrors the whole order. This doesn't
    # change the cost, but rounding errors make it seem lower.
    distances = pairwise(Euclidean(), fixed_points(300); dims = 2)
    clusters = ehclust(distances; linkage = :ward, branchorder = :banded_anti_robinson)
    @test clusters.order == reverse([
        #! format: off
        92, 5, 193, 30, 86, 199, 294, 29, 150, 111, 24, 218, 131, 4, 299, 232, 251, 217, 154, 270,
        300, 237, 174, 212, 43, 281, 112, 155, 87, 48, 106, 73, 213, 169, 10, 276, 280, 295, 242, 198,
        179, 63, 54, 236, 25, 286, 192, 226, 245, 248, 91, 204, 170, 141, 151, 126, 252, 101, 9, 208,
        164, 271, 266, 246, 203, 184, 247, 102, 159, 96, 39, 14, 20, 178, 83, 115, 202, 291, 284, 260,
        139, 214, 279, 103, 272, 127, 190, 71, 8, 240, 108, 177, 26, 65, 128, 133, 109, 46, 7, 166,
        258, 273, 239, 171, 27, 152, 70, 210, 21, 90, 84, 153, 147, 148, 119, 104, 31, 123, 113, 182,
        129, 79, 282, 56, 205, 211, 224, 100, 37, 42, 80, 244, 118, 206, 268, 163, 98, 238, 180, 200,
        287, 17, 162, 249, 293, 142, 274, 74, 124, 250, 168, 161, 18, 156, 61, 55, 230, 288, 263, 99,
        225, 36, 181, 143, 269, 137, 187, 219, 256, 130, 68, 49, 275, 149, 62, 67, 136, 194, 125, 188,
        231, 262, 11, 93, 23, 105, 243, 175, 117, 257, 144, 81, 255, 35, 6, 69, 207, 289, 186, 167,
        75, 94, 50, 264, 195, 220, 283, 201, 176, 229, 12, 138, 85, 60, 41, 157, 22, 66, 292, 3,
        13, 173, 267, 88, 110, 16, 132, 47, 185, 233, 120, 59, 122, 296, 298, 235, 95, 216, 158, 278,
        215, 89, 234, 172, 297, 254, 191, 51, 32, 114, 196, 2, 259, 253, 277, 76, 45, 40, 221, 134,
        197, 64, 209, 52, 146, 28, 57, 107, 72, 135, 19, 1, 183, 265, 33, 228, 165, 78, 241, 15,
        222, 77, 140, 121, 285, 227, 58, 290, 145, 34, 97, 53, 116, 223, 261, 38, 44, 160, 189, 82,
        #! format: on
    ])
    @test clusters.order == walked_leaves(clusters)

    # Both orders of two leaves have the same cost, so the `:gruvaeus_wainer` order stays. A single leaf has no merges
    # to order.
    distances = pairwise(Euclidean(), [0 1]; dims = 2)
    @test ehclust(distances; branchorder = :banded_anti_robinson).order ==
          ehclust(distances; branchorder = :gruvaeus_wainer).order
    @test ehclust(zeros(1, 1); branchorder = :banded_anti_robinson).order == [1]
end

@testset "banded_anti_robinson_numbered_levels" begin
    # Named groups with numbered subgroups, and numbered groups. Each has a case with fewer than 300 leaves (7 moves per
    # merge) and one with 300 leaves (2 moves per merge). The numbers keep their order, and the cost is lower than for
    # `:gruvaeus_wainer`.
    for n_points in (60, 300)
        distances = pairwise(Euclidean(), fixed_points(n_points); dims = 2)
        group_per_point = [mod(index, 4) + 1 for index in 1:n_points]
        subgroup_per_point = [mod(div(index, 7), 3) + 1 for index in 1:n_points]
        named_groups = ["G$(group)" for group in group_per_point]
        for (groups, subgroups) in ((named_groups, subgroup_per_point), (group_per_point, nothing))
            gruvaeus_wainer = ehclust(distances; linkage = :ward, branchorder = :gruvaeus_wainer, groups, subgroups)
            clusters = ehclust(distances; linkage = :ward, branchorder = :banded_anti_robinson, groups, subgroups)
            if subgroups === nothing
                @test issorted(groups[clusters.order])
            else
                for group in unique(groups)
                    @test issorted([subgroups[leaf] for leaf in clusters.order if groups[leaf] == group])
                end
            end
            @test clusters.order == walked_leaves(clusters)
            @test banded_anti_robinson_cost(distances, clusters.order) <
                  banded_anti_robinson_cost(distances, gruvaeus_wainer.order)
        end
    end
end

@testset "grouped_named_subgroups_order" begin
    # The clustering places the subgroups of the second group as [4, 3]. Naming them the same as the subgroups of the
    # first group doesn't change this, because a subgroup is nested in its group.
    distances = squared_distances([0, 1, 10, 11])
    for subgroups in (["x", "y", "z", "w"], ["a", "b", "a", "b"])
        clusters = ehclust(distances; linkage = :ward_presquared, groups = [1, 1, 2, 2], subgroups)
        @test clusters.order == [1, 2, 4, 3]
    end
end
