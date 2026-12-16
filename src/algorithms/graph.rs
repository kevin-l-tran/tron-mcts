pub struct GridGraph {
    pub width: usize,
    pub height: usize,
    pub adj: Vec<[usize; 4]>,
    pub null: usize,
}

impl GridGraph {
    pub fn new(width: usize, height: usize) -> GridGraph {
        let null = width * height;
        let mut adj = vec![[null; 4]; width * height];

        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;

                adj[i] = [
                    if y > 0 { i - width } else { null },
                    if x + 1 < width { i + 1 } else { null },
                    if y + 1 < height { i + width } else { null },
                    if x > 0 { i - 1 } else { null },
                ];
            }
        }

        GridGraph {
            width,
            height,
            adj,
            null,
        }
    }

    pub fn cell(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }
}
