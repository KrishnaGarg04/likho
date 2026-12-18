# Blind human rating

OCR scores show whether the spelling is right. This measures what OCR can't: can Hindi readers read the
text, and does it look like it belongs on the surface?

Raters see SDXL-alone and likho images mixed in a fixed random order, named r01, r02, ... They are not told
which system made which image.

## Steps

1. **Export the images.** In `examples/colab_pipeline.ipynb`, after the benchmark run, run cell 8. Download
   `rating_images.zip` and `rating_key.csv`.
2. **Commit the images, not the key.** Unzip `rating_images.zip` into this folder (giving `rating/images/r01.jpg` ...)
   and push. Keep `rating_key.csv` private until the ratings are in, so raters can't look up the answers.
3. **Create the form.** Open https://script.google.com, start a new project, paste `create_form.gs`, set
   `NUM_IMAGES` to the number of images, and run `createRatingForm`. The execution log prints the link to share
   and the responses sheet.
4. **Collect ratings.** Send the link to at least 5 people who read Hindi. About 8 minutes each.
5. **Score it.** Download the responses sheet as CSV and run:

   ```bash
   python rating/analyze.py responses.csv rating_key.csv
   python rating/analyze.py responses.csv rating_key.csv --fluent-only   # only fluent/comfortable readers
   ```

   It prints, per system: clearly legible %, legible %, mean naturalness (1–5) with a 95% interval, and the
   per-prompt likho-minus-SDXL difference. The per-prompt table goes to `rating_results.csv`.

After the ratings are in, commit `rating_key.csv` and the results so others can check them.
