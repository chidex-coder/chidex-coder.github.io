# Portfolio website

Source for my data portfolio: [chidex-coder.github.io](https://chidex-coder.github.io)

## How it's built

A single page, hosted on GitHub Pages and built with Jekyll. There are no external scripts or trackers.

- `index.md`: tells Jekyll which layout to use for the home page
- `_layouts/portfolio.html`: the page itself, including its text, styles and chart
- `assets/`: portrait and font
- `images/C.V.pdf`: the CV that visitors download

## How to update

- **Text or projects:** edit `_layouts/portfolio.html`.
- **CV:** upload a new PDF with the same name, `C.V.pdf`, to `images/`.

GitHub Pages rebuilds the site a minute or two after each commit.

## Data and font

The chart uses the data in [CO2-Emissions-and-Renewable-Energy](https://github.com/chidex-coder/CO2-Emissions-and-Renewable-Energy). The font is Schibsted Grotesk, under the SIL Open Font License.
