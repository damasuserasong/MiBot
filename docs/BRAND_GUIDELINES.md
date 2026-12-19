# MiBot & ATIC — Unified Brand Guidelines

**Version:** 1.1 (Reconciles Brand Identity v1.0 & Brand Guidelines v0.2)
**Date:** 2026-12-18
**Design Tokens:** [`site/brand-tokens.css`](../site/brand-tokens.css)
**Logo Assets:** `site/assets/logos/` (copied unaltered from supplied PNGs)

---

## 1. Reconciliation Summary (v1.0 vs. v0.2 → v1.1)

| Topic | v1.0 (Digital Design System) | v0.2 (Brand Ecosystem Board) | Unified Decision (v1.1) |
|---|---|---|---|
| **Logos** | Geometric "M" with nodes; simplified ATIC node cluster | Supplied horizontal logos are **final**; do not redraw or recolor | Use supplied **MiBot** and **ATIC** PNGs unaltered on matching dark-emerald surfaces (`>= 25%` clear space). Replace with SVG/transparent masters once exported. |
| **Primary CTA Contrast** | Forest Green (`#1D5940`) + white text | Audited WCAG: white on Intelligence Green (`#2E8B62`) fails AA (`4.2:1`) | **Light zones:** `#1D5940` Forest Green + white (`8.2:1`). **Dark zones:** `#4FB88A` Mint 400 + `#133A29` Deep Emerald text (`5.1:1`). |
| **Status Palette** | Success `#23845B`, Warning `#D99A35`, Error `#C84B4B`, Info `#4786B8` | Amber `#C98A1B`/`#7A4F00`, Red `#B4342D`/`#9C2A24` | Standardize on high-contrast AA pairs: Success `#23845B`, Warning `#C98A1B` line / `#7A4F00` text, Error `#B4342D` line / `#9C2A24` text, Info `#2B628E` text / `#4786B8` line. |
| **Desktop App Navigation** | 8-item Graphite sidebar | Flagged discrepancy vs. 5-tab v0.1 GUI | Document honestly: **v0.1** ships the 5-tab read-only Tkinter GUI; **v0.2** roadmap upgrades to the 8-item Graphite sidebar. |
| **Tagline** | *"Intelligence Behind Every Trading Decision."* | Same master line + ecosystem equation | Keep master line for hero; use *"MiBot + ATIC = A Smarter, More Informed Trading Experience."* in ecosystem section. |

---

## 2. Logos & Usage Rules

The supplied **MiBot** (faceted emerald "M" with connected nodes — *AI Trading Intelligence*) and **ATIC** (connected-node cluster — *AI Trader Intelligence Collector*) marks are **final**:

- **Files:**
  - `site/assets/logos/mibot-horizontal-on-dark.png`
  - `site/assets/logos/atic-horizontal-on-dark.png`
- **Do not** redraw, recolor, distort, rotate, re-typeset, or add drop shadows/glows.
- Always render on matching deep-emerald dark surfaces (`#0D2F21` / `#133A29`) so edges blend cleanly without harsh borders.
- Maintain clear space of at least **25% of the logo height** on all sides.

---

## 3. Color System (WCAG 2.1 AA Compliant)

### Primary & Ecosystem Palette
| Token | Hex | Role |
|---|---|---|
| Deep Emerald | `#133A29` | Brand base, navigation, hero zones, footer |
| Forest Green | `#1D5940` | Primary buttons & links on light backgrounds (`8.2:1` with white) |
| Intelligence Green | `#2E8B62` | Chart lines, decorative accents, light-mode focus rings (never white text) |
| Soft Mint | `#B8E3CE` | Hero highlights, subtle dark-zone labels, connected pills (`9.0:1` on Deep Emerald) |
| Mint 400 (ext.) | `#4FB88A` | Primary buttons & accent text on dark backgrounds (`5.1:1` on Deep Emerald) |
| Mint 50 (ext.) | `#EAF4EE` | Soft table headers, code blocks, subtle card washes |

### Neutrals & Accessible Controls
| Token | Hex | Role |
|---|---|---|
| Graphite | `#151B19` | Primary text (light mode), dark-mode page background |
| Dark Slate | `#202A26` | Dark-mode cards and elevated surfaces |
| Slate | `#52615A` | Secondary text on light backgrounds |
| Cloud White | `#F6F8F6` | Light-mode page background |
| Pure White | `#FFFFFF` | Light-mode cards, primary text on dark surfaces |
| Border Grey | `#DCE4DE` | Decorative card dividers (`1.3:1` — not for form controls) |
| Control Edge (light / dark) | `#7A8B82` / `#7E9187` | Form input borders and toggle tracks |

### Status Colors (Meaningful States Only)
- **Success:** `#23845B` (connected, healthy, approved)
- **Warning:** `#C98A1B` border / `#7A4F00` text (caution, waking, attention required)
- **Error:** `#B4342D` border / `#9C2A24` text (risk veto, failed, destructive actions)
- **Information:** `#4786B8` border / `#2B628E` text (neutral system notices)

Never rely on color alone — pair status states with explicit text labels and numeric signs (`+40.00`, `-30.00`).

---

## 4. Typography & Layout

- **Primary UI Font:** `Inter` (`400`, `500`, `600`, `700`) with clean system sans-serif fallback.
- **Technical / Numeric Font:** `JetBrains Mono` with `font-variant-numeric: tabular-nums` for IDs, timestamps, checksums, counts, and CLI commands.
- **Scale:** Hero `48–56px` desktop (`32px` mobile), Page H1 `36–42px`, Section H2 `26–30px`, Card H3 `18–20px`, Body `15–16px` (`1.6` line height, max ~70ch), Metadata/labels `12–14px`.
- **Spacing & Radii:** `8px` spacing scale; radii `6px` (chips/controls), `10px` (buttons/inputs), `16px` (cards). Max content width `1120px`.
- **Motion:** Restrained `150–200ms` transitions only; respect `prefers-reduced-motion: reduce`.

---

## 5. Brand Voice & Privacy Accuracy

- **Tone:** Direct, calm, technically precise, and transparent — like a quantitative research team, never a signal-selling promoter.
- **Preferred terms:** *AI-powered trading research*, *market intelligence*, *risk governance*, *read-only collection*, *explicit opt-in consent*, *independent model evaluation*.
- **Banned terms:** *guaranteed profits*, *100% accurate*, *risk-free trading*, *passive income*, *profit machine*, *beat the market*.
- **Accurate privacy claims:**
  - ATIC is strictly read-only: it cannot place, modify, or close trades.
  - Shared AI training contribution is **opt-in and revoked by default**.
  - Broker passwords, raw account numbers, balances, names, and MT5 comments are stripped or hashed locally before storage/upload. *(Free-text journal notes are uploaded as written if journal sharing is enabled, so traders are advised not to enter personal identifiers there.)*

---

## 6. Accessibility Checklist

- Text contrast `>= 4.5:1` (`3:1` large text / UI borders).
- Visible `2px` focus rings on every interactive control (`#2E8B62` light, `#4FB88A` dark).
- Full keyboard navigability and `aria-expanded` / `aria-live` announcements on mobile nav and live API status updates.
- Light and dark theme support via `data-theme="light" | "dark"` on `<html>` (defaults to OS preference).
- Mandatory research and trading risk disclaimer in the website footer.
