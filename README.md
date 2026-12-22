# cgnicholls.github.io

The source of [cgnicholls.github.io](https://cgnicholls.github.io), built with [Astro](https://astro.build) and published by GitHub Pages. Every push to `main` rebuilds and publishes the site.

## Where things are

| Path | What it holds |
| --- | --- |
| `src/content/posts/` | The posts, one Markdown (`.md`) or MDX (`.mdx`) file each. The file name becomes the address. |
| `src/charts/` | Charts and diagrams, drawn from their data when the site is built |
| `public/` | Files served as they are: share pictures, the playable Coup bot |
| `src/pages/`, `src/layouts/`, `src/styles/` | The home page and the design |

## Adding a post

Create `src/content/posts/my-post.md`:

```markdown
---
title: My post
description: One sentence that says what it is about.
date: 2027-01-15
---

Text, with maths such as $e^{i\pi} = -1$, code blocks and pictures.
```

Keep pictures beside the post and write `![What it shows](./picture.png)`. They are resized automatically. Use `.mdx` when a post needs charts.

## Running it

```shell
npm install
npm run dev      # preview at http://localhost:4321
npm run build    # writes the finished site to dist/
```
