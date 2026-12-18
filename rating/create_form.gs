/**
 * Builds the likho blind rating form in Google Forms.
 *
 * How to use:
 *   1. Commit the exported images to the repo as rating/images/r01.jpg, r02.jpg, ... and push.
 *   2. Go to https://script.google.com -> New project, paste this whole file, set NUM_IMAGES below.
 *   3. Click Run (function: createRatingForm) and allow the permissions it asks for.
 *   4. Open View -> Logs (or Execution log): it prints the link to share and the responses sheet.
 *
 * Raters see each image with two questions. They are not told which system made which image.
 */

const IMAGE_BASE = 'https://raw.githubusercontent.com/KrishnaGarg04/likho/main/rating/images/';
const NUM_IMAGES = 40;          // how many rNN.jpg files you committed
const IMAGES_PER_PAGE = 5;      // a page break after every few images keeps phones responsive

const LEGIBILITY_CHOICES = [
  'Yes, clearly / हाँ, साफ़ पढ़ सकता हूँ',
  'With effort / मुश्किल से',
  'No, or it is not real Hindi / नहीं, या यह असली हिंदी नहीं है',
];

function createRatingForm() {
  const form = FormApp.create('Hindi text in images: quick rating (likho study)');
  form.setDescription(
    'You will see ' + NUM_IMAGES + ' images that contain Hindi text. For each one, answer two quick ' +
    'questions. There are no right answers; go with your first impression. About 8 minutes.\n\n' +
    'आपको ' + NUM_IMAGES + ' तस्वीरें दिखेंगी जिनमें हिंदी लिखी है। हर तस्वीर के लिए दो छोटे सवाल हैं। ' +
    'जो पहली नज़र में लगे, वही चुनें। लगभग 8 मिनट।'
  );
  form.setCollectEmail(false);
  form.setProgressBar(true);

  form.addMultipleChoiceItem()
    .setTitle('How well do you read Hindi (Devanagari)? / आप हिंदी कितनी अच्छी पढ़ते हैं?')
    .setChoiceValues(['Fluently / धाराप्रवाह', 'Comfortably / आराम से', 'A little / थोड़ा'])
    .setRequired(true);

  for (let k = 1; k <= NUM_IMAGES; k++) {
    if ((k - 1) % IMAGES_PER_PAGE === 0) {
      form.addPageBreakItem().setTitle('Images ' + k + '–' + Math.min(k + IMAGES_PER_PAGE - 1, NUM_IMAGES));
    }
    const name = 'r' + (k < 10 ? '0' + k : String(k));
    const blob = UrlFetchApp.fetch(IMAGE_BASE + name + '.jpg').getBlob();
    form.addImageItem().setTitle('[' + k + '] Image ' + k).setImage(blob);

    form.addMultipleChoiceItem()
      .setTitle('[' + k + '] Legibility: can you read the Hindi text? / क्या आप हिंदी पढ़ पा रहे हैं?')
      .setChoiceValues(LEGIBILITY_CHOICES)
      .setRequired(true);

    form.addScaleItem()
      .setTitle('[' + k + '] Naturalness: does the text look like it really belongs on that surface? / ' +
                'क्या लिखावट उस जगह पर असली लगती है?')
      .setBounds(1, 5)
      .setLabels('Clearly fake / साफ़ नकली', 'Looks real / असली लगती है')
      .setRequired(true);
  }

  const sheet = SpreadsheetApp.create('likho rating responses');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());

  Logger.log('Share this link with raters: ' + form.getPublishedUrl());
  Logger.log('Edit the form: ' + form.getEditUrl());
  Logger.log('Responses sheet: ' + sheet.getUrl());
}
