# Axolittle

**Draw something. A tiny AI in your browser tab learns to grow it from one cell. Cut it in half, and it heals.**

No server. No GPU. No API key. No dependencies. One 103 KB HTML file.

![A purple cat is drawn, learned by the network, grown from one cell, cut in half, and healed](media/demo.gif)

### [Try it →](https://ayazai.github.io/axolittle/)

Or download [`index.html`](index.html) and double-click it. It works offline.

## What is happening

Every dot is a cell. A cell sees only the cells touching it, and all of them run the same neural network of **3,904 numbers**. No cell knows the whole picture, and nothing is in charge. The shape appears because each cell has learned what to become from its neighbours, which is also why it heals.

| | |
|---|---|
| **Training happens in the tab** | You draw, it learns. A test drawing took 74 seconds on a 4-core machine with no GPU. |
| **The link is the creature** | "Copy link" puts the entire network in the URL, one character per number. There is no database. |
| **It really heals** | Drag across it, or cut it in half. The survivors rebuild the rest. |
| **Private** | Your drawing never leaves your device. |

## How it fits

- **A 12 KB engine.** [`src/engine.c`](src/engine.c) holds the cells, the network and hand-written backpropagation, compiled to WebAssembly SIMD. A test checks its gradients against finite differences.
- **A stem cell.** Learning from nothing was slow and blurry. So every creature starts from the same pre-trained weights, which have practised on hundreds of random doodles and only need to specialise. See [`tools/pretrain.mjs`](tools/pretrain.mjs).
- **Several petri dishes.** Each worker thread trains its own pool of creatures, injures some of them, and shares what it learned after every round.
- **Six bits per number.** The last quarter of training runs through the same rounding the link uses, so the creature you share is the one you saw.

## Limits

- The world is 32 × 32 cells. Bold shapes work much better than fine lines.
- Every part must touch. Cells spread by contact, so loose pieces cannot grow.
- Small details come out soft. "Train more" can sharpen them.
- Links are about 4,000 characters. Some apps shorten or cut long links.

## Build it yourself

```sh
pip install ziglang       # the C compiler, only needed if you change the engine
npm run engine            # src/engine.c -> build/engine.wasm
npm run build             # everything -> index.html
npm test
```

## Credits

The idea comes from [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) by Mordvintsev, Randazzo, Niklasson and Levin (2020). The mushroom, octopus and fish were trained from [Noto Emoji](https://github.com/googlefonts/noto-emoji). Built with Claude.

MIT licensed.
