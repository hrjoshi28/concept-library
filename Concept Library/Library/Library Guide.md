# Using the Concept Library

Open the [Concept Catalog](Catalog.base) to browse by topic. The **Review** view shows finished guides and **Drafts** shows work in progress.

New notes start in **Drafts**. Run **Templates: Insert template**, then select **Study guide** or **DSA problem**. Set the `topic` to match the section so the catalog can group it. When the guide is ready to share, move it to its topic folder, set `status: Ready` and `publish: true`, and commit its Markdown and any publication assets.

| Section | What belongs here |
| --- | --- |
| Tensor Foundations | NumPy, axis semantics, tensor operations |
| LLM Inference | KV cache, prefill and decoding |
| Post-training | PPO, DPO, preference optimization |
| Mathematics | Linear algebra, probability, optimization |
| DSA | Coding problems, patterns, invariants, and complexity |

## Diagrams and review

Keep editable Excalidraw drawings in **Sketches**. Use **Media** for figures and clips shared with a guide. During review, answer the last question before revealing the solution. Link related guides when they explain a prerequisite or show how the same idea transfers.

## Web preview

From the notes repository, run `./site/build.sh` and then `node site/preview.mjs`. The local preview runs at [127.0.0.1:8128](http://127.0.0.1:8128/). Quartz includes notes with `publish: true` and their referenced assets. The vault and local preview use the same Markdown source. GitHub Actions builds and deploys the public site after a push to `main`. Keep unpublished work and its attachments in **Drafts** or **\_assets**.
