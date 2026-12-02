use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::source::Cell;

pub(crate) struct Graph {
    pub parents: Vec<Vec<usize>>,
    pub children: Vec<Vec<usize>>,
    pub order: Vec<usize>,
    pub errors: Vec<Option<String>>,
}

impl Graph {
    pub fn new(cells: &[Cell]) -> Self {
        let mut writers = BTreeMap::<&str, Vec<usize>>::new();
        for (index, cell) in cells.iter().enumerate() {
            for name in &cell.names.writes {
                writers.entry(name).or_default().push(index);
            }
        }
        let mut parents = vec![BTreeSet::new(); cells.len()];
        let mut children = vec![Vec::new(); cells.len()];
        let mut errors: Vec<_> = cells.iter().map(|cell| cell.error.clone()).collect();
        for (name, owners) in &writers {
            if owners.len() > 1 {
                let locations: Vec<_> = owners.iter().map(|&i| (i + 1).to_string()).collect();
                for &i in owners {
                    errors[i].get_or_insert_with(|| {
                        format!(
                            "`{name}` is written by cells {}. Move its writes into one cell.",
                            locations.join(", ")
                        )
                    });
                }
            }
        }
        for (i, cell) in cells.iter().enumerate() {
            for name in &cell.names.reads {
                if let Some(owners) = writers.get(name.as_str()) {
                    parents[i].extend(owners.iter().copied().filter(|&j| i != j));
                }
            }
            for &parent in &parents[i] {
                children[parent].push(i);
            }
        }

        let mut remaining: Vec<_> = parents.iter().map(BTreeSet::len).collect();
        let mut ready: BTreeSet<_> = (0..cells.len()).filter(|&i| remaining[i] == 0).collect();
        let mut order = Vec::with_capacity(cells.len());
        while let Some(i) = ready.pop_first() {
            order.push(i);
            for &child in &children[i] {
                remaining[child] -= 1;
                if remaining[child] == 0 {
                    ready.insert(child);
                }
            }
        }
        for (i, count) in remaining.into_iter().enumerate() {
            if count > 0 {
                errors[i]
                    .get_or_insert_with(|| "Cell has or depends on a circular dependency.".into());
                order.push(i);
            }
        }
        Self {
            parents: parents
                .into_iter()
                .map(|set| set.into_iter().collect())
                .collect(),
            children,
            order,
            errors,
        }
    }
}

pub(crate) fn reachable(
    start: impl IntoIterator<Item = usize>,
    edges: &[Vec<usize>],
) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    let mut queue: VecDeque<_> = start.into_iter().collect();
    while let Some(i) = queue.pop_front() {
        if found.insert(i) {
            queue.extend(edges[i].iter().copied());
        }
    }
    found
}
