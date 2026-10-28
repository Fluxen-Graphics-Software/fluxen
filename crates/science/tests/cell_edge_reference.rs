use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
struct HalfEdge {
    start: (i32, i32),
    end: (i32, i32),
    direction: u8,
}

fn cell_edge_cycles(width: usize, height: usize, mask: &[bool]) -> Vec<Vec<HalfEdge>> {
    let foreground = |x: i32, y: i32| -> bool {
        x >= 0
            && y >= 0
            && x < width as i32
            && y < height as i32
            && mask[y as usize * width + x as usize]
    };
    let mut edges = Vec::new();
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            if !foreground(x, y) {
                continue;
            }
            for (direction, neighbor, start, end) in [
                (0, (x, y - 1), (x, y), (x + 1, y)),
                (1, (x + 1, y), (x + 1, y), (x + 1, y + 1)),
                (2, (x, y + 1), (x + 1, y + 1), (x, y + 1)),
                (3, (x - 1, y), (x, y + 1), (x, y)),
            ] {
                if !foreground(neighbor.0, neighbor.1) {
                    edges.push(HalfEdge {
                        start,
                        end,
                        direction,
                    });
                }
            }
        }
    }

    let mut outgoing = BTreeMap::<(i32, i32), Vec<usize>>::new();
    for (index, edge) in edges.iter().enumerate() {
        outgoing.entry(edge.start).or_default().push(index);
    }
    let mut successors = vec![usize::MAX; edges.len()];
    for (index, edge) in edges.iter().enumerate() {
        let candidates = outgoing
            .get(&edge.end)
            .expect("every boundary vertex has an outgoing edge");
        assert!(candidates.len() <= 2, "cell-edge saddle degree is bounded");
        successors[index] = *candidates
            .iter()
            .min_by_key(|&&candidate| {
                let turn = (edges[candidate].direction + 4 - edge.direction) % 4;
                // Keep the foreground cell on the right and resolve diagonal saddles by
                // taking the tight right turn first, so touching cells remain separate rings.
                match turn {
                    1 => 0,
                    0 => 1,
                    3 => 2,
                    _ => 3,
                }
            })
            .unwrap();
    }

    let mut visited = vec![false; edges.len()];
    let mut cycles = Vec::new();
    for start in 0..edges.len() {
        if visited[start] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut current = start;
        loop {
            assert!(!visited[current], "cycle must close at its own start");
            visited[current] = true;
            cycle.push(edges[current]);
            current = successors[current];
            if current == start {
                break;
            }
            assert!(current < edges.len(), "successor must be a valid edge");
            assert!(cycle.len() <= edges.len(), "cycle is bounded by edge count");
        }
        cycles.push(cycle);
    }
    cycles
}

fn signed_double_area(cycle: &[HalfEdge]) -> i64 {
    cycle
        .iter()
        .map(|edge| {
            i64::from(edge.start.0) * i64::from(edge.end.1)
                - i64::from(edge.end.0) * i64::from(edge.start.1)
        })
        .sum()
}

#[test]
fn cell_edge_reference_preserves_area_and_closes_all_small_masks() {
    for bits in 0_u32..(1 << 16) {
        let mask: Vec<_> = (0..16).map(|index| bits & (1 << index) != 0).collect();
        let cycles = cell_edge_cycles(4, 4, &mask);
        let traced_edges: usize = cycles.iter().map(Vec::len).sum();
        let expected_edges = mask
            .iter()
            .enumerate()
            .map(|(index, &inside)| {
                if !inside {
                    return 0;
                }
                let x = (index % 4) as i32;
                let y = (index / 4) as i32;
                [(x, y - 1), (x + 1, y), (x, y + 1), (x - 1, y)]
                    .into_iter()
                    .filter(|&(nx, ny)| {
                        nx < 0
                            || ny < 0
                            || nx >= 4
                            || ny >= 4
                            || !mask[ny as usize * 4 + nx as usize]
                    })
                    .count()
            })
            .sum::<usize>();
        assert_eq!(
            traced_edges, expected_edges,
            "edge partition for {bits:#06x}"
        );
        let area: i64 = cycles.iter().map(|cycle| signed_double_area(cycle)).sum();
        assert_eq!(area, 2 * mask.iter().filter(|&&pixel| pixel).count() as i64);
        assert!(cycles.iter().all(|cycle| !cycle.is_empty()));
    }
}

#[test]
fn cell_edge_reference_resolves_diagonal_saddles_into_simple_rings() {
    let cycles = cell_edge_cycles(2, 2, &[true, false, false, true]);
    assert_eq!(cycles.len(), 2);
    assert!(cycles.iter().all(|cycle| cycle.len() == 4));
}
