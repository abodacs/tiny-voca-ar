// The social preview card (Open Graph image). The layout's meta tags and the build step that renders the card
// (scripts/og-image.ts) both read these, so the tags always describe the file that ships.

// The line under the brand in the site header (layouts/SiteLayout.astro); the card repeats it.
export const TAGLINE = "نموذج نُطقٍ عربيّ من 4.5 مليون معامل — يقرأ التشكيل كما كُتب، ويعمل في متصفّحك.";

export const OG_IMAGE = {
  path: "/og.png",
  type: "image/png",
  width: 1200,
  height: 630,
  alt: `شعار tiny-voca-ar. على خلفية داكنة، وتحته: ${TAGLINE}`,
  // Size budget for the shipped card, in bytes.
  maxBytes: 100_000,
} as const;
