# Concept Library

Visual notes on mathematics, machine learning, and data structures and algorithms. Open the `Concept Library` folder as an Obsidian vault to edit the notes. The catalog and templates are under `Library`.

Multi-chapter courses — such as the 14-chapter **NumPy Foundations** track under `Concept Library/Tensor Foundations/`, the 17-chapter **PyTorch Foundations** track under `Concept Library/PyTorch Foundations/`, the first-principles **ML Foundations** track under `Concept Library/ML Foundations/`, and the **Implement ML Papers From Scratch** track under `Concept Library/Papers From Scratch/` — use an `index.md` track hub and zero-padded numeric prefixes (`01 - ...`, `02 - ...`) so both Obsidian's Catalog and Quartz's Explorer preserve reading order.

The [CS336 lecture notes](Concept%20Library/CS336/index.md) use the course's lecture numbers. Add the note to the track index and keep its interactive figures in `Concept Library/Media/CS336/`.

Keep unfinished notes in `Drafts`. When a guide is ready to share, move it to its topic folder, set `publish: true`, and commit the note and its referenced media. Pushing to `main` triggers the GitHub Pages workflow.

## Local preview

With Node.js 24 and npm installed, run these commands from the repository root.

```sh
./site/build.sh
node site/preview.mjs
```

Open [the local preview](http://127.0.0.1:8128/).
