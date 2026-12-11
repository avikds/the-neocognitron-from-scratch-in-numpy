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

---

Built on Deep-ML.
