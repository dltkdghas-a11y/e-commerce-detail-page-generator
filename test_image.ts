import { GoogleGenAI, HarmCategory, HarmBlockThreshold } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
async function test() {
  try {
    const response = await ai.models.generateContent({
      model: "gemini-3.1-flash-image",
      contents: "A cute cat",
      config: {
        safetySettings: [
          { category: HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold: HarmBlockThreshold.BLOCK_NONE },
        ],
        imageConfig: { aspectRatio: "9:16", imageSize: "1K" }
      }
    });
    console.log("Success");
  } catch (e) {
    console.error(e);
  }
}
test();
