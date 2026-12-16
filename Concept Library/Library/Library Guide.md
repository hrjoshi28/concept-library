# Using the Concept Library

Open the [Concept Catalog](Catalog.base) to browse by topic. The **Review** view shows finished guides and **Drafts** shows work in progress.

New notes start in **Drafts**. Run **Templates: Insert template**, then select **Study guide** or **DSA problem**. Set the `topic` to match the section so the catalog can group it. When the guide is ready to share, move it to its topic folder, set `status: Ready` and `publish: true`, and commit its Markdown and any publication assets.

For sequential multi-chapter courses (such as the 14-chapter NumPy Foundations track under `Tensor Foundations`, the 17-chapter PyTorch Foundations track under `PyTorch Foundations`, the first-principles ML Foundations track under `ML Foundations`, and the Implement ML Papers From Scratch track under `Papers From Scratch`), add a track hub `index.md` and prefix chapters with zero-padded numbers (`01 - ...`, `02 - ...`) so both `Catalog.base` and Quartz's sidebar Explorer preserve the exact teaching order. Keep exercises self-contained with collapsed answer callouts rather than linking to local-only servers.

| Section | What belongs here |
| --- | --- |
| CS336 | Independent lecture companions for Language Modeling from Scratch. Keep Stanford's lecture numbers even when writing out of sequence. |
| Tensor Foundations | NumPy, axis semantics, tensor operations |
| PyTorch Foundations | PyTorch tensors, storage/strides, autograd, `nn.Module`, memory/AMP, LLM attention, `torch.compile`, Dispatcher, `torch.func`, distributed scaling |
| ML Foundations | First-principles ML & Transformer geometry: attention as differentiable memory, positional geometry, Transformer blocks, linear/SSM memory, optimization & scaling |
| Papers From Scratch | Brick-by-brick PyTorch implementations of landmark ML papers (Attention Is All You Need, GPT-2, BERT, ViT, LLaMA, DeepSeek-V3, ResNet, U-Net, VGG) with verified training runs |
| LLM Inference | KV cache, prefill and decoding |
| Post-training | PPO, DPO, preference optimization |
| Mathematics | Linear algebra, probability, optimization |
| DSA | Coding problems, patterns, invariants, and complexity |

## Diagrams and review

Keep editable Excalidraw drawings in **Sketches**. Use **Media** for figures and clips shared with a guide. During review, answer the last question before revealing the solution. Link related guides when they explain a prerequisite or show how the same idea transfers.

## Web preview

From the notes repository, run `./site/build.sh` and then `node site/preview.mjs`. The local preview runs at [127.0.0.1:8128](http://127.0.0.1:8128/). Quartz includes notes with `publish: true` and their referenced assets. The vault and local preview use the same Markdown source. GitHub Actions builds and deploys the public site after a push to `main`. Keep unpublished work and its attachments in **Drafts** or **\_assets**.

## Learning design standard

Design for durable reconstruction and transfer, not passive reading. Each guide opens with a central idea and observable mastery outcomes; uses a meaningful worked example and explicit coordinate/equation reasoning; fades support into independent problems; and closes with key takeaways and cold recall. Diagrams and controls should expose a mechanism, not decorate the page. Keep advanced internals optional. Use short-answer prediction before reveal, corrective feedback, and spaced revisits. A suggested schedule is next day and about a week later; adapt it to actual retrieval success.

Evidence informing this design: [Dunlosky et al. (2013), effective learning techniques](https://doi.org/10.1177/1529100612453266); [Weinstein et al. (2018), teaching the science of learning](https://doi.org/10.1186/s41235-017-0087-y); [Renkl et al. (2004), fading worked solution steps](https://doi.org/10.1023/B:TRUC.0000021815.74806.f6); [Butler (2010), retrieval and transfer](https://pubmed.ncbi.nlm.nih.gov/20804289/). These inform the structure; the effectiveness of this specific library has not been measured.
