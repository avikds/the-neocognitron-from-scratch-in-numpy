# The Neocognitron from Scratch in NumPy

Neocognitron: A Self-organizing Neural Network Model for a Mechanism of Pattern Recognition Unaffected by Shift in Position (Fukushima, 1980), rebuilt in NumPy. Build the paper's network: a 16 x 16 input layer followed by three modules, each an S-layer of feature-extracting cells and a C-layer of cells that blur their response over position. Cells are grouped into cell-planes, and every cell of a plane uses the same input synapses shifted to its own place. Write the S-cell with its shunting inhibitory V-cell and the selectivity parameter r, the C-cell with its lateral inhibition and saturation, and the run of the whole cascade. Then write the paper's learning without a teacher: in every S-layer, pick the S-cell with the largest output in each S-column, keep at most one representative per cell-plane, and reinforce only the synapses of the planes that sent one. The final script shows a few digit-like patterns, shown at random positions and never labelled, organising the network so that each one drives its own cell of the last layer, and then shows that shifted, distorted and noisy copies drive the same cell. It ends by changing r to show the trade-off the paper describes between telling similar patterns apart and tolerating distortion.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** plane_sums
- [x] **2.** v_cell
- [x] **3.** s_cells
- [x] **4.** c_cells
- [x] **5.** run_network
- [x] **6.** column_candidates
- [x] **7.** representatives
- [x] **8.** reinforce
- [x] **9.** self_organise
- [x] **10.** recognise
- [x] **11.** invariance_report

## Results

```
[1] the five patterns, each 7 x 7, placed on the 16 x 16 input layer U0 at random positions
      1         2         4         7         C         
      ...#...   .#####.   ....#..   #######   ..####.   
      ..##...   #.....#   ...##..   ......#   .#.....   
      .#.#...   ......#   ..#.#..   .....#.   #......   
      ...#...   ....##.   .#..#..   ....#..   #......   
      ...#...   ..##...   #######   ...#...   #......   
      ...#...   .#.....   ....#..   ..#....   .#.....   
      .#####.   #######   ....#..   .#.....   ..####.   
    layers: U0 16x16 -> U_S1 24x16x16 -> U_C1 24x8x8 -> U_S2 24x8x8 -> U_C2 24x4x4 -> U_S3 24x4x4 -> U_C3 24
    selectivity r = [4.0, 3.0, 1.5], reinforcement q = [1.0, 16.0, 16.0], alpha = 0.5
    before learning, the last layer for the centred patterns: [11, 11, 11, 12, 12]

[2] learning without a teacher: 20 rounds, every pattern once per round at a random shift of up to 3 cells
    cell-planes that learned something: U_S1 24 of 24, U_S2 24 of 24, U_S3 8 of 24
    response of U_C3 to each centred pattern (only cells that respond):
      1   cell 3: 0.715
      2   cell 1: 0.671
      4   cell 9: 0.747
      7   cell 20: 0.803
      C   cell 13: 0.752

[3] shift: every pattern at all 49 positions with dy, dx in -3..3
    cells of the centred patterns: {'1': 3, '2': 1, '4': 9, '7': 20, 'C': 13}, all different: True
    share of the 49 shifted copies that reach the same cell: 1: 1.00  2: 1.00  4: 1.00  7: 1.00  C: 1.00

[4] distorted copies, each at 5 positions (never shown during learning)
    examples for the 4:
      bent               taller             wider              gaps               noise              
      ................   ................   ................   ................   ................   
      ................   ................   ................   ................   ................   
      ................   ................   ................   ................   ................   
      ................   ................   ................   ................   ................   
      ................   ................   ................   ................   ................   
      ................   ................   ................   ................   ................   
      ......#.........   ......#.........   .......#........   ......#.........   ......#......#..   
      .....##.........   .....##.........   .....###........   .....#..........   .....###........   
      ....#.#.........   ....#.#.........   ....#..#........   ....#.#.........   ....#.#.........   
      ...#..#.........   ...#..#.........   ...#...#........   ...#............   ...#..#.........   
      ...#######......   ...#..#.........   ..########......   ..#######.......   ..#######.....#.   
      .......#........   ..#######.......   .......#........   ......#.........   ......#.........   
      .......#........   ......#.........   .......#........   ......#.........   ......#.........   
      ................   ......#.........   ................   ................   ................   
      ................   ................   ................   ................   ............#...   
      ................   ................   ................   ................   ................   
    lower part bent     1: 1.0  2: 1.0  4: 0.6  7: 1.0  C: 1.0
    stretched taller    1: 1.0  2: 1.0  4: 1.0  7: 1.0  C: 1.0
    stretched wider     1: 0.2  2: 1.0  4: 1.0  7: 1.0  C: 1.0
    two points missing  1: 0.8  2: 0.8  4: 0.4  7: 0.2  C: 1.0
    four noise points   1: 1.0  2: 1.0  4: 1.0  7: 1.0  C: 1.0
    patterns it never saw (X, L, T) reach cells: [[-1], [20], [-1]]

[5] selectivity of the upper S-layers: telling patterns apart against tolerating distortion
    r (U_S1, U_S2, U_S3)     distinct cells   shift agreement   distortion agreement
    (4.0, 1.5, 1.5)           3 of 5           0.97              0.82  (the paper's values)
    (4.0, 3.0, 1.5)           5 of 5           1.00              0.88
    (4.0, 5.0, 5.0)           5 of 5           0.94              0.54
```
