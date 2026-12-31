import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { CATEGORY_SLUGS } from './data/categories';

const log = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/log' }),
  schema: ({ image }) =>
    z.object({
      title: z.string(),
      date: z.coerce.date(),
      category: z.enum(CATEGORY_SLUGS),
      /** Small mono line above the title — "FILM · 35MM", "1,400 WORDS". */
      kicker: z.string(),
      /** One or two sentences. Used on the strip, the rail and the log. */
      blurb: z.string(),
      /** Optional. Without one, the hatched placeholder stands in. */
      image: image().optional(),
      imageAlt: z.string().optional(),
      /**
       * Optional. Several images shown together on the entry page, in this
       * order — the stages of one drawing, a run of frames. `image` is still
       * the one that stands for the entry everywhere else (the strip, the
       * cards, the log), so it is usually one of these as well.
       */
      gallery: z
        .array(
          z.object({
            image: image(),
            alt: z.string(),
            /** A few words under the image — "Construction lines". */
            caption: z.string().optional(),
            /**
             * Optional. Made by tools/stage-layers.py: a sheet of tracing
             * paper holding what was drawn at this stage, and at any stages
             * just before it that have no layer of their own. Not a picture
             * but data in its channels. When the last image in the gallery
             * has one, and so does another, the entry page takes the drawing
             * apart into them, in 3D.
             */
            layer: image().optional(),
            /**
             * Optional, with a layer: a few words for its sheet in the 3D
             * view — "Head and ribcage". Without them, the caption names it.
             */
            sheet: z.string().optional(),
          }),
        )
        .optional(),
      /**
       * Optional. Places elsewhere on the web, each on its own scrap of paper
       * under the body, in this order.
       */
      links: z
        .array(
          z.object({
            name: z.string(),
            /** The whole address, https:// and all. */
            url: z.url(),
            note: z.string(),
            /** A screenshot of it. Without one, the scrap is just the words. */
            image: image().optional(),
          }),
        )
        .optional(),
      /**
       * The gallery is a run of separate frames — a roll, a walk — rather
       * than the stages of one piece, so it is never put on the homepage
       * slider, which is for comparing a before with an after.
       */
      series: z.boolean().default(false),
      /** Text shown inside the placeholder when there is no image. */
      slot: z.string().default('no image yet'),
      draft: z.boolean().default(false),
    }),
});

export const collections = { log };
