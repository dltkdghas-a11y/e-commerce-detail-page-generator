import "dotenv/config";
import fs from "fs";
import express from "express";
import path from "path";
import multer from "multer";
import { GoogleGenAI, HarmCategory, HarmBlockThreshold } from "@google/genai";
import { createServer as createViteServer } from "vite";
import sharp from "sharp";
import cors from "cors";

const originalConsoleLog = console.log;
console.log = (...args: any[]) => {
  try {
    originalConsoleLog(...args);
  } catch (e: any) {
    if (e && e.code !== "EPIPE") throw e;
  }
};

const originalConsoleError = console.error;
console.error = (...args: any[]) => {
  try {
    originalConsoleError(...args);
  } catch (e: any) {
    if (e && e.code !== "EPIPE") throw e;
  }
};

sharp.cache(false);

const safeWrite = (res: express.Response, data: string) => {
  if (!res.writableEnded && !res.closed) {
    try { res.write(data); } catch (e) { if (e && e.code !== "EPIPE") console.error("safeWrite error", e); }
  }
};

const startKeepAlive = (req: express.Request, res: express.Response) => {
  res.setHeader("Content-Type", "application/json");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders();
  // Write 64KB of spaces immediately to flush any proxy buffers
  try { res.write(" ".repeat(65536) + "\n"); } catch (e) {}
  const keepAlive = setInterval(() => {
    if (!res.writableEnded && !res.closed) {
      // Write 16KB of spaces every 2 seconds
      try { res.write(" ".repeat(16384) + "\n"); } catch (e) { clearInterval(keepAlive); }
    } else {
      clearInterval(keepAlive);
    }
  }, 2000);
  req.on("close", () => clearInterval(keepAlive));
  res.on("error", () => clearInterval(keepAlive));
  res.on("finish", () => clearInterval(keepAlive));
  return keepAlive;
};

process.stdout.on('error', (err: any) => { if (err.code !== 'EPIPE') console.error(err); });
process.stderr.on('error', (err: any) => { if (err.code !== 'EPIPE') console.error(err); });

process.on("uncaughtException", (err: any) => {
  if (err.code !== "EPIPE") console.error("UNCAUGHT EXCEPTION:", err);
});
process.on("unhandledRejection", (reason: any, promise) => {
  if (reason && reason.code !== "EPIPE") console.error("UNHANDLED REJECTION:", reason);
});

async function combineImages(images: Express.Multer.File[]): Promise<{ buffer: Buffer; mimeType: string }> {
  if (images.length === 1) {
    return { buffer: fs.readFileSync(images[0].path), mimeType: images[0].mimetype };
  }
  
  // Resize images to a reasonable size to prevent server OOM
  const resizedBuffers = await Promise.all(images.map(async img => {
    return await sharp(fs.readFileSync(img.path))
      .resize({ width: 1024, height: 1024, fit: 'inside', withoutEnlargement: true })
      .toBuffer();
  }));

  const metadatas = await Promise.all(resizedBuffers.map(buf => sharp(buf).metadata()));
  
  const totalWidth = metadatas.reduce((sum, meta) => sum + (meta.width || 0), 0);
  const maxHeight = Math.max(...metadatas.map(meta => meta.height || 0));
  
  let currentLeft = 0;
  const composites = resizedBuffers.map((buf, i) => {
    const composite = { input: buf, left: currentLeft, top: 0 };
    currentLeft += (metadatas[i].width || 0);
    return composite;
  });
  
  const combinedBuffer = await sharp({
    create: {
      width: totalWidth,
      height: maxHeight,
      channels: 4,
      background: { r: 255, g: 255, b: 255, alpha: 1 }
    }
  })
  .composite(composites)
  .jpeg({ quality: 80 }) // Use JPEG to save memory/bandwidth
  .toBuffer();
  
  return { buffer: combinedBuffer, mimeType: 'image/jpeg' };
}

const uploadDir = path.join(process.cwd(), "uploads");
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}
const upload = multer({ dest: uploadDir });

const cleanupFiles = (req: express.Request) => {
  if (req.file) {
    try { fs.unlinkSync(req.file.path); } catch (e) {}
  }
  if (req.files) {
    const files = req.files as { [fieldname: string]: Express.Multer.File[] };
    for (const key in files) {
      files[key].forEach(file => {
        try { fs.unlinkSync(file.path); } catch (e) {}
      });
    }
  }
};

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(cors());

  process.on('uncaughtException', (err) => {
    console.error('Uncaught Exception:', err);
  });
  process.on('unhandledRejection', (reason, promise) => {
    console.error('Unhandled Rejection at:', promise, 'reason:', reason);
  });

  // Setup Gemini AI client
  // Will throw an error later when used if key is missing, which is expected by AI Studio guidelines
  let ai: GoogleGenAI | null = null;
  const getAiClient = () => {
    if (!ai) {
      const key = process.env.GEMINI_API_KEY;
      if (!key)
        throw new Error("GEMINI_API_KEY environment variable is required.");
      ai = new GoogleGenAI({
        apiKey: key,
        httpOptions: { headers: { "User-Agent": "aistudio-build" } },
      });
    }
    return ai;
  };

  const generateContentWithRetry = async (
    client: any,
    options: any,
    retries = 2,
    maxBudget = 50000
  ) => {
    let attempt = 0;
    const startTime = Date.now();
    while (attempt < retries) {
      try {
        if (!options.config) options.config = {};
        if (!options.config.httpOptions) options.config.httpOptions = {};
        
        const elapsed = Date.now() - startTime;
        const remainingTime = maxBudget - elapsed;
        
        if (remainingTime < 3000) {
           throw new Error("[504 Timeout] 서버 요청 시간이 초과되었습니다.");
        }
        
        options.config.httpOptions.timeout = Math.min(
          options.config.httpOptions.timeout || 45000,
          remainingTime
        );

        let timeoutId: NodeJS.Timeout;
        const timeoutPromise = new Promise<any>((_, reject) => {
          timeoutId = setTimeout(() => reject(new Error("[504 Timeout] 내부 강제 타임아웃")), remainingTime);
        });

        try {
          const result = await Promise.race([
            client.models.generateContent(options),
            timeoutPromise
          ]);
          clearTimeout(timeoutId!);
          return result;
        } catch (err) {
          clearTimeout(timeoutId!);
          throw err;
        }
      } catch (error: any) {
        attempt++;
        const elapsed = Date.now() - startTime;
        
        const isTimeout =
          error.name === "AbortError" ||
          error.message?.includes("aborted") ||
          error.message?.includes("timeout") ||
          error.message?.includes("DEADLINE_EXCEEDED") ||
          error.status === 504;
        const is503 =
          error.status === 503 ||
          error.message?.includes("503") ||
          error.message?.includes("UNAVAILABLE") ||
          error.message?.includes("high demand") ||
          error.message?.includes("overloaded");
        const isQuota = 
          error.message?.includes("spending cap") || 
          error.message?.includes("할당량") ||
          error.message?.includes("billing");
        const is429 =
          error.status === 429 ||
          error.message?.includes("429") ||
          error.message?.includes("Exhausted") ||
          error.message?.includes("RESOURCE_EXHAUSTED");

        if (isQuota) {
          error.message = "API 키의 결제 설정이나 남은 할당량을 확인해주세요.";
          throw error;
        }

        if (isTimeout || attempt >= retries || (!is503 && !is429) || elapsed > 50000) {
          let prefix = "";
          if (isTimeout) prefix = "[504 Timeout] ";
          if (is503) prefix = "[503 Overload] ";
          if (is429) prefix = "[429 RateLimit] ";
          error.message = prefix + (error.message || "");
          throw error;
        }
        
        console.warn(`Gemini API Error (Attempt ${attempt}/${retries}, ${elapsed}ms elapsed). Retrying...`, error.message);
        await new Promise(r => setTimeout(r, 1000 * attempt));
      }
    }
  };

  const getErrorStatus = (error: any): number => {
    if (typeof error.status === "number") return error.status;
    if (
      error.message?.includes("429") ||
      error.message?.includes("Exhausted") ||
      error.message?.includes("할당량")
    )
      return 429;
    if (
      error.message?.includes("503") ||
      error.message?.includes("UNAVAILABLE") ||
      error.message?.includes("high demand")
    )
      return 503;
    return 500;
  };

  app.use(express.json({ limit: "50mb" }));
  app.use(express.urlencoded({ limit: "50mb", extended: true }));

  try {
    app.post(
      "/api/get-prompt",
      upload.fields([
        { name: "imageA", maxCount: 1 },
        { name: "imageB", maxCount: 1 },
      ]),
      async (req, res, next) => {
        console.log("-> /api/process-context called");
        const keepAlive = startKeepAlive(req, res);
        try {
          const files =
            (req.files as { [fieldname: string]: Express.Multer.File[] }) || {};
          const imageA = files["imageA"]?.[0];
          const imageB = files["imageB"]?.[0];
          const cutIndex = req.body.cutIndex || "1";
          const totalCuts = req.body.totalCuts || "1";
          const isNoMatch = req.body.isNoMatch === "true";
          const previousPrompts = req.body.previousPrompts;

          if (!imageA || !imageB) {
            throw new Error(
              "Both Layout Reference (Image A) and Product Image (Image B) are required.",
            );
          }

          const unsupportedFormat = [imageA, imageB].find(img => img && (img.mimetype.includes('heic') || img.mimetype.includes('heif')));
          if (unsupportedFormat) {
            throw new Error("지원하지 않는 이미지 형식입니다 (HEIC 등). 다른 이미지를 사용해주세요.");
          }

          const client = getAiClient();

          let analysisResponse;
          try {
            const extraContext = previousPrompts
              ? `\n\nCRITICAL RULE - AVOID DUPLICATION: Below are the prompts and copy generated for PREVIOUS cuts in this sequence. You MUST NOT repeat the same marketing phrases, hooks, or angles used in the previous cuts. Create a fresh, UNIQUE angle for this cut.\n\n--- PREVIOUS CUTS ---\n${previousPrompts}\n-----------------------\n`
              : "";

            const textPrompt = isNoMatch
              ? `You are an expert e-commerce art director and top-tier luxury copywriter.
Image 1 is the Vibe & Layout Reference.
Image 2 is the Target Product (provided ONLY for context).
This is cut ${cutIndex} out of ${totalCuts} for this product detail page.
${extraContext}
IMPORTANT: The image generation model will receive a SINGLE combined image. In your output prompt, DO NOT use terms like "Image 1" or "Image 2". Instead, refer to them as "the LEFT half" (the design template) and "the RIGHT half" (the target product).

Since this cut is NOT explicitly matched to feature a specific product photo, your job is to write a detailed prompt for an image generation model to create a supplementary or lifestyle image that perfectly matches the vibe of Image 1, but with new Korean copy tailored to the Target Product (Image 2).

1. ANALYZE TARGET PRODUCT: Understand the product in Image 2 to write relevant copy.
2. EXHAUSTIVE LAYOUT DESCRIPTION: Extract background style, colors, lighting, exact text colors, fonts, and graphic text effects from Image 1. You MUST describe the ENTIRE layout and structure of Image 1 from top to bottom. If there are review boxes with rounded corners, star ratings (e.g., 5 blue stars), hashtags, dividers, or specific graphic icons (like an airplane or sun), you MUST explicitly list them in your prompt so the image model knows to draw them. The image model WILL NOT copy the layout unless you explicitly describe EVERY UI element in your prompt. CRITICAL FOR PLAIN BACKGROUNDS: If Image 1 has a very plain or solid color background (e.g. mostly white with just text), you MUST explicitly instruct the image model: "Keep the background entirely plain and simple solid color. Do NOT add any decorative elements, frames, props, or background images. Do not hallucinate layout elements that are not present in the LEFT half."
3. NO STRICT PRODUCT REQUIREMENT: Instruct the image generation model to create a scene, lifestyle shot, or text-focused layout that matches Image 1's style. It does NOT need to strictly feature the exact product from Image 2, but it should look like it belongs in the same catalog.
4. CREATE NEW KOREAN COPY & ENFORCE CHARACTER COUNTS: Write highly persuasive, professional Korean text tailored to the Target Product. 
- MATCH THE TEXT BLOCKS: You MUST provide Korean copy for EVERY text block present in Image 1 (e.g., main titles, subtitles, tags, review boxes). Do not skip structural blocks.
- STRICT CHARACTER COUNT MATCHING: You MUST count/analyze the exact number of characters (Korean syllables, including spaces and symbols) in each corresponding text block in the Reference Image (Image 1 / LEFT half). The generated Korean copy for that specific block MUST match the reference's character count as closely as possible (ideally EXACTLY the same number of characters, or within a maximum deviation of +/- 1 character). This is a rigid layout constraint to prevent text overflow or underflow and keep visual proportions.
- HIGH COHERENCE BETWEEN COPIES (NO SEPARATE FEEL): The Main Copy and Sub-copy (or subtitle) MUST NOT feel disconnected, unrelated, or separate. They MUST form a highly cohesive, unified marketing message. The Main Copy should deliver a striking, context-relevant hook, and the Sub-copy should immediately connect to and support that hook naturally (e.g., Main Copy: "손안의 짜릿한 힘" -> Sub-copy: "새로운 감각의 운동 경험"). They must share the same narrative theme, logical connection, and style.
- FUNCTIONAL & INSTRUCTIONAL MATCHING (CRITICAL): Check if the Target Product Image (Image 2) shows a demonstration of how to use, hold, start, or operate the product (e.g., hands winding, arrows showing starting/operating method). If it is a functional demonstration or instruction, the Korean copy MUST explain/teach that specific start method or operation (e.g. "밀어주고 놓으면 끝!", "화살표 방향으로 태엽 감기") instead of using generic marketing phrases (like "손목 근력, 완벽한 컨트롤"). The copy must perfectly align with what is being shown in the photo!
- STRICT ACCURACY: The copy MUST be based ONLY on the actual visual features or explicit text (translated if necessary) found in the Target Product image (Image 2). You are FORBIDDEN from inventing, guessing, or making up features that are not visible.
- EXTREMELY MINIMAL TEXT (CRITICAL): Detail pages are hard to read if there are too many words. You MUST aggressively cut down the text. Use ONLY 1 short main title and, if absolutely necessary, 1 short subtitle (e.g., maximum 3-4 words per line). DO NOT write long paragraphs, descriptions, or excessive bullet points. Less is more. Keep it extremely brief.
- Use short sentences or noun phrases that strictly match the reference's syllable/character count length.
5. EXACT TEXT MAPPING: You MUST map each text string to its corresponding UI element in the layout (e.g., "Inside the rounded review box, write '...'"). You MUST enclose any text to be rendered in double quotes.
5. FIT TO CANVAS: The final image will be 9:16. Adjust spacing if needed.
6. NO HUMAN MODELS FROM REFERENCE: Do not include or describe any human models, faces, or people from the Reference Image (Image 1). However, if the Target Product (Image 2) includes human models demonstrating the product, you MAY include them. Focus solely on the product and layout.
7. STRICT LANGUAGE RULE: EVERY text overlay must be Korean.

Provide ONLY the final generation prompt string instructing the image AI. Do not include markdown blocks or your own explanations.`
              : `You are an expert e-commerce art director and top-tier luxury copywriter.
Image 1 is the Vibe & Layout Reference.
Image 2 is the Target Product.
This is cut ${cutIndex} out of ${totalCuts} for this product detail page.

Your job is to write a detailed prompt for an image generation model to create a new, synthesized product image.
${extraContext}
IMPORTANT: The image generation model will receive a SINGLE combined image. In your output prompt, DO NOT use terms like "Image 1" or "Image 2". Instead, refer to them as "the LEFT half" (the design template) and "the RIGHT half" (the target product).

1. ANALYZE TARGET PRODUCT: Identify the exact product in Image 2. What is its main function and usage? Note any models and their poses in Image 2. If there is Chinese or foreign text explaining features, translate and use those exact features. DO NOT invent, guess, or hallucinate features that are not explicitly shown or stated in Image 2.
2. EXHAUSTIVE LAYOUT DESCRIPTION: Extract the background style, color palette, lighting mood, EXACT text colors, font weights, typography, text placement regions, and GRAPHIC TEXT EFFECTS (like white outlines, strokes, drop shadows, gradient fills) from Image 1. You MUST describe the ENTIRE layout and structure of Image 1 from top to bottom. If there are review boxes with rounded corners, star ratings (e.g., 5 blue stars), hashtags, dividers, or specific graphic icons (like an airplane or sun), you MUST explicitly list them in your prompt so the image model knows to draw them. The image model WILL NOT copy the layout unless you explicitly describe EVERY UI element in your prompt. You MUST explicitly state the EXACT text colors and font styles for EACH line of text in the final prompt based on Image 1. DO NOT carry over any dark text from Image 2. If Image 1 uses a white stroke around blue text, explicitly instruct the image model to use that exact stroke. CRITICAL FOR PLAIN BACKGROUNDS: If Image 1 has a very plain or solid color background (e.g. mostly white with just text), you MUST explicitly instruct the image model: "Keep the background entirely plain and simple solid color. Do NOT add any decorative elements, frames, props, or background images. Do not hallucinate layout elements that are not present in the LEFT half."
3. REMOVE INAPPROPRIATE PROPS: Identify props in Image 1 that are strictly for its specific product (like clothes hangers for shirts). Explicitly instruct the image generation model to EXCLUDE these props. The Target Product must be presented naturally for its own category.
4. CREATE NEW KOREAN COPY & ENFORCE CHARACTER COUNTS: Write entirely new, highly persuasive, professional Korean text (main title, subtitle, review texts) tailored ONLY to the Target Product. 
- MATCH THE TEXT BLOCKS: You MUST provide Korean copy for EVERY text block present in Image 1 (e.g., main titles, subtitles, tags, review boxes). Do not skip structural blocks.
- DO NOT copy the original text from Image 1, create new copy that matches the Target Product.
- STRICT CHARACTER COUNT MATCHING: You MUST count/analyze the exact number of characters (Korean syllables, including spaces and symbols) in each corresponding text block in the Reference Image (Image 1 / LEFT half). The generated Korean copy for that specific block MUST match the reference's character count as closely as possible (ideally EXACTLY the same number of characters, or within a maximum deviation of +/- 1 character). This is a rigid layout constraint to prevent text overflow or underflow and keep visual proportions.
- HIGH COHERENCE BETWEEN COPIES (NO SEPARATE FEEL): The Main Copy and Sub-copy (or subtitle) MUST NOT feel disconnected, unrelated, or separate. They MUST form a highly cohesive, unified marketing message. The Main Copy should deliver a striking, context-relevant hook, and the Sub-copy should immediately connect to and support that hook naturally (e.g., Main Copy: "손안의 짜릿한 힘" -> Sub-copy: "새로운 감각의 운동 경험"). They must share the same narrative theme, logical connection, and style.
- FUNCTIONAL & INSTRUCTIONAL MATCHING (CRITICAL): Check if the Target Product Image (Image 2) shows a demonstration of how to use, hold, start, or operate the product (e.g., hands winding, arrows showing starting/operating method). If it is a functional demonstration or instruction, the Korean copy MUST explain/teach that specific start method or operation (e.g. "밀어주고 놓으면 끝!", "화살표 방향으로 태엽 감기") instead of using generic marketing phrases (like "손목 근력, 완벽한 컨트롤"). The copy must perfectly align with what is being shown in the photo!
- STRICT ACCURACY: The copy MUST be based ONLY on the actual visual features or explicit text (translated if necessary) found in the Target Product image (Image 2). You are FORBIDDEN from inventing, guessing, or making up features that are not visible.
- DO NOT repeat the same generic phrases. Since this is cut ${cutIndex}, focus on a UNIQUE selling point, specific emotion, or distinct feature of the product to ensure the copy is varied across the detail page.
- Keep the text concise, natural, and highly realistic for a modern Korean e-commerce site.
- DO NOT use overly poetic, abstract, or dramatic phrases (e.g., avoid "빛을 재구성하는 기술", "본질에 집중한", "당신만의 퍼포먼스", "완벽한 시야를 요구합니다").
- Focus on practical benefits, clear features, or simple emotional appeal. 
- EXTREMELY MINIMAL TEXT (CRITICAL): Detail pages are hard to read if there are too many words. You MUST aggressively cut down the text. Keep it extremely brief. Use ONLY 1 short main title and maximum 1 short subtitle (e.g., 3-4 words per line). Avoid long descriptions or complex sentences. Specify EXACTLY what should be written.
- Use short sentences or noun phrases that strictly match the reference's syllable/character count length. Example: "가볍고 편안한 착용감", "자외선 99% 완벽 차단".
5. EXACT TEXT MAPPING: Specify the exact Korean texts to be overlaid on the final image. IMPORTANT: You MUST enclose any text to be rendered in double quotes (e.g. "가볍고 편안한 착용감") to ensure the image model renders the text exactly without typos or hallucination. You MUST explicitly map each text string to its corresponding UI element in the layout (e.g., "Inside the rounded review box, write '...'", "Next to the 5 stars, write '...'").
6. FIT TO CANVAS: Note that the final image will be generated in a 9:16 aspect ratio. If Image 1 is taller than this, explicitly instruct the model to compress the vertical spacing or slightly scale down elements so that ALL sections (top to bottom) are fully included in the new image and nothing is cut off.
7. NO HUMAN MODELS FROM REFERENCE: Do not include or describe any human models, faces, or people from the Reference Image (Image 1). However, if the Target Product (Image 2) includes human models demonstrating the product, you MAY include them. Focus solely on the product and layout.
8. STRICT LANGUAGE RULE: Ignore any Chinese/foreign text in Image 2. EVERY text overlay must be Korean.

Provide ONLY the final generation prompt string instructing the image AI. Do not include markdown blocks or your own explanations.`;

            analysisResponse = await generateContentWithRetry(client, {
              model: "gemini-2.5-flash",
              contents: {
                parts: [
                  {
                    inlineData: {
                      data: fs.readFileSync(imageA.path).toString("base64"),
                      mimeType: imageA.mimetype,
                    },
                  },
                  {
                    inlineData: {
                      data: fs.readFileSync(imageB.path).toString("base64"),
                      mimeType: imageB.mimetype,
                    },
                  },
                  { text: textPrompt },
                ],
              },
              config: {
                httpOptions: { timeout: 45000 },
                safetySettings: [
                  {
                    category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold: HarmBlockThreshold.BLOCK_NONE,
                  },
                  {
                    category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    threshold: HarmBlockThreshold.BLOCK_NONE,
                  },
                  {
                    category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold: HarmBlockThreshold.BLOCK_NONE,
                  },
                  {
                    category: HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold: HarmBlockThreshold.BLOCK_NONE,
                  },
                ],
              },
            });
          } catch (error: any) {
            console.error("Gemini API Error (Analyze):", error.message);
            throw new Error(`AI 분석 실패: ${error.message}`);
          }

          let generationPrompt = "";
          try {
            if (analysisResponse && analysisResponse.text) {
              generationPrompt = analysisResponse.text.replace(/```[a-z]*\n/gi, "").replace(/```/gi, "").trim();
            } else {
              let reason = "텍스트 모델에서 결과가 반환되지 않았습니다.";
              if (analysisResponse.candidates?.[0]?.finishReason) {
                reason = `생성 중단됨 (사유: ${analysisResponse.candidates[0].finishReason})`;
              }
              if (analysisResponse.promptFeedback?.blockReason) {
                reason = `프롬프트 차단됨 (사유: ${analysisResponse.promptFeedback.blockReason})`;
              }
              throw new Error(`분석 실패: ${reason}`);
            }
          } catch (e: any) {
            console.error("Text extraction failed:", e);
            throw new Error(e.message || "Text extraction failed");
          }

          console.log(`Generated prompt:`, generationPrompt);

          clearInterval(keepAlive);
          safeWrite(res, JSON.stringify({ prompt: generationPrompt }));
          try { res.end(); } catch (e) {}
        } catch (e: any) {
          
          console.error("Error during analysis:", e.message);
          clearInterval(keepAlive);
          // Let the error flow to the original user and stop saying its overload
          safeWrite(res, 
            JSON.stringify({
              error:
                e.message || "An unexpected error occurred during analysis.",
            }),
          );
          try { res.end(); } catch (e) {}
        } finally {
          clearInterval(keepAlive);
          cleanupFiles(req);
        }
      },
    );
  } catch (err) {
    console.error("Fatal routing error analysis:", err);
  }

  // API Route 2: Render final image using gemini-2.5-flash-image
  app.post(
    "/api/make-image",
    upload.fields([
      { name: "imageA", maxCount: 1 },
      { name: "imageB", maxCount: 1 },
    ]),
    async (req, res) => {
      console.log("-> /api/render called");
      const keepAlive = startKeepAlive(req, res);
      
      try {
        const files =
          (req.files as { [fieldname: string]: Express.Multer.File[] }) || {};
        const imageA = files["imageA"]?.[0];
        const imageB = files["imageB"]?.[0];
        const generationPrompt = req.body.prompt;
        const isNoMatch = req.body.isNoMatch === "true";

        if (!imageA || !imageB || !generationPrompt) {
          throw new Error("Images and prompt are required.");
        }

        const unsupportedFormat = [imageA, imageB].find(img => img && (img.mimetype.includes('heic') || img.mimetype.includes('heif')));
        if (unsupportedFormat) {
          throw new Error("지원하지 않는 이미지 형식입니다 (HEIC 등). 다른 이미지를 사용해주세요.");
        }

        const client = getAiClient();

        let imageResponse;
        try {
          const textPrompt = isNoMatch
            ? `Create a new e-commerce detail page image.
The provided input image contains TWO images combined side-by-side. 
The LEFT half is the definitive DESIGN TEMPLATE (Background, Layout, Typography, Graphic Elements). 
The RIGHT half is the Target Product (Context Only).

CRITICAL RULES:
1. COMPLETE DESIGN OVERRIDE (USE LEFT HALF): The generated image MUST look like an EXACT STRUCTURAL CLONE of the LEFT half. You MUST keep every single UI element, box, divider, star rating, badge, background pattern, and layout block from the LEFT half. Only change the product image and text.
2. NO HALLUCINATED DESIGNS ON PLAIN BACKGROUNDS: If the LEFT half is mostly empty, plain, or has a very simple background (which often happens in the lower sections of a detail page), you MUST KEEP it plain and simple. DO NOT invent, hallucinate, or add new design elements, frames, or decorative graphics that are not present in the LEFT half.
3. NO HALLUCINATED PRODUCTS: Create a lifestyle scene, abstract graphic, or text-focused layout that matches the aesthetic of the LEFT half and suits the context of the RIGHT half. IF you include the product in this scene, IT MUST BE EXACTLY THE PRODUCT FROM THE RIGHT HALF. Do NOT invent, hallucinate, or use a similar but different product. If you cannot place the exact product, do not include any product at all.
4. EXTREME TYPOGRAPHY MATCHING: The generated Korean text MUST perfectly match the color, font, and GRAPHIC STYLE of the text in the LEFT half. If the text in the LEFT half has a white stroke/outline, drop shadow, or specific thickness, your generated text MUST have the EXACT SAME stroke/outline and shadow.
5. EXTREMELY MINIMAL TEXT: DO NOT hallucinate extra text. Only write the exact words requested. Do not fill the image with long sentences. Keep it very clean and minimal.
6. NO TYPOS ALLOWED: You MUST render the Korean text EXACTLY as specified in the prompt below, character by character. Do not introduce typos, do not hallucinate words, and do not scramble the letters.
7. NO HUMAN MODELS FROM REFERENCE: DO NOT include any human models, faces, or people from the Reference Image (LEFT half) in the generated image. If the Target Product (RIGHT half) contains a human model, you MAY include them. Focus solely on the product and the layout.
8. FIT TO CANVAS: Ensure ALL elements fit entirely within this 9:16 generated image. Condense vertical spacing if the LEFT half is taller.
9. STRICT LANGUAGE: ALL text must be strictly in Korean. No foreign characters.

Detailed Instructions & Copy:
${generationPrompt}`
            : `Create a new e-commerce detail page image.
The provided input image contains TWO images combined side-by-side. 
The LEFT half is the definitive DESIGN TEMPLATE (Background, Layout, Typography, Graphic Elements). 
The RIGHT half is the TARGET PRODUCT to be placed into the template.

CRITICAL RULES:
1. COMPLETE DESIGN OVERRIDE (USE LEFT HALF): The generated image MUST look like an EXACT STRUCTURAL CLONE of the LEFT half. You MUST keep every single UI element, review box, divider, star rating, badge, background pattern, and layout block from the LEFT half. DO NOT copy the layout or background of the RIGHT half.
2. NO HALLUCINATED DESIGNS ON PLAIN BACKGROUNDS: If the LEFT half is mostly empty, plain, or has a very simple background, you MUST KEEP it plain and simple. DO NOT invent, hallucinate, or add new design elements, frames, or decorative graphics that are not present in the LEFT half.
3. EXACT PRODUCT CLONE (USE RIGHT HALF): You MUST copy the product from the RIGHT half EXACTLY as it is. DO NOT alter its shape, color, branding, labels, text on the product, or any physical details. DO NOT generate a similar product; it must be 100% IDENTICAL to the product shown in the RIGHT half.
4. EXTREME TYPOGRAPHY MATCHING: The generated Korean text MUST perfectly match the color, font, and GRAPHIC STYLE of the text in the LEFT half.
5. EXTREMELY MINIMAL TEXT: DO NOT hallucinate extra text. Only write the exact words requested. Do not fill the image with long sentences. Keep it very clean and minimal.
6. NO TYPOS ALLOWED: You MUST render the Korean text EXACTLY as specified in the prompt below, character by character. Do not introduce typos, do not hallucinate words, and do not scramble the letters.
7. NO INAPPROPRIATE PROPS: DO NOT blindly copy functional props from the LEFT half that don't make sense for the RIGHT half's product.
8. NO HUMAN MODELS FROM REFERENCE: DO NOT include any human models, faces, or people from the Reference Image (LEFT half) in the generated image. If the Target Product (RIGHT half) contains a human model, you MAY include them. Focus solely on the product and the layout.
9. FIT TO CANVAS: Ensure ALL elements fit entirely within this 9:16 generated image. Condense vertical spacing if the LEFT half is taller.
10. STRICT LANGUAGE: ALL text must be strictly in Korean. No foreign characters.

Detailed Instructions & Copy:
${generationPrompt}`;

          const combinedImage = await combineImages([imageA, imageB]);
          
          imageResponse = await generateContentWithRetry(client, {
            model: "gemini-3.1-flash-image",
            contents: {
              parts: [
                {
                  inlineData: {
                    data: combinedImage.buffer.toString("base64"),
                    mimeType: combinedImage.mimeType,
                  },
                },
                { text: textPrompt },
              ],
            },
            config: {
              httpOptions: { timeout: 45000 },
              safetySettings: [
                {
                  category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_HARASSMENT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
              ],
              imageConfig: { aspectRatio: "9:16", imageSize: "1K" },
            },
          });
        } catch (error: any) {
          console.error("Gemini API Error (Render):", error.message);
          throw new Error(`이미지 렌더링 실패: ${error.message}`);
        }

        let generatedBase64 = null;
        if (imageResponse.candidates?.[0]?.content?.parts) {
          for (const part of imageResponse.candidates[0].content.parts) {
            if (part.inlineData) {
              generatedBase64 = part.inlineData.data;
              break;
            }
          }
        }

        if (!generatedBase64) {
          let reason = "결과가 반환되지 않았습니다.";
          if (imageResponse.candidates?.[0]?.finishReason) {
            reason = `생성 중단됨 (사유: ${imageResponse.candidates[0].finishReason})`;
          }
          if (imageResponse.promptFeedback?.blockReason) {
            reason = `프롬프트 차단됨 (사유: ${imageResponse.promptFeedback.blockReason})`;
          }
          throw new Error(`이미지 생성 실패: ${reason}`);
        }

        try {
          const buffer = Buffer.from(generatedBase64, 'base64');
          const resizedBuffer = await sharp(buffer)
            .resize({ width: 780, withoutEnlargement: true })
            .jpeg({ quality: 95 })
            .toBuffer();
          generatedBase64 = resizedBuffer.toString('base64');
        } catch(err) {
          console.error("Error resizing generated image on server:", err);
        }

        clearInterval(keepAlive);
        safeWrite(res, 
          JSON.stringify({
            result: {
              imageBase64: `data:image/jpeg;base64,${generatedBase64}`,
              analysis: generationPrompt,
            },
          }),
        );
        try { res.end(); } catch (e) {}
      } catch (e: any) {
        
        console.error("Error during render:", e.message);
        clearInterval(keepAlive);
        // Let the error flow to the original user and stop saying its overload
        safeWrite(res, 
          JSON.stringify({
            error:
              e.message ||
              "An unexpected error occurred during image generation.",
          }),
        );
        try { res.end(); } catch (e) {}
      } finally {
        clearInterval(keepAlive);
        cleanupFiles(req);
      }
    },
  );

  // API Route 3: Edit existing result (prompt only)
  app.post(
    "/api/edit-prompt",
    upload.fields([
      { name: "imageA", maxCount: 1 },
      { name: "imageB", maxCount: 1 },
      { name: "extraImage", maxCount: 10 },
    ]),
    async (req, res) => {
      console.log("-> /api/edit-prompt called");
      const keepAlive = startKeepAlive(req, res);
      
      try {
        const files =
          (req.files as { [fieldname: string]: Express.Multer.File[] }) || {};
        const imageA = files["imageA"]?.[0];
        const imageB = files["imageB"]?.[0];
        const extraImages = files["extraImage"] || [];
        const previousPrompt = req.body.prompt;
        const userInstruction = req.body.userInstruction;

        if (!imageA || !imageB || !previousPrompt || !userInstruction) {
          throw new Error("Images, prompt, and instruction are required.");
        }

        const unsupportedFormat = [imageA, imageB, ...extraImages].find(img => img && (img.mimetype.includes('heic') || img.mimetype.includes('heif')));
        if (unsupportedFormat) {
          throw new Error("지원하지 않는 이미지 형식입니다 (HEIC 등). 다른 이미지를 사용해주세요.");
        }

        const client = getAiClient();

        let newPromptResponse;
        let analyzeRetries = 10;
        let analyzeDelay = 5000;

        const hasExtra = extraImages.length > 0;

        const promptParts: any[] = [
          {
            inlineData: {
              data: fs.readFileSync(imageA.path).toString("base64"),
              mimeType: imageA.mimetype,
            },
          },
          {
            inlineData: {
              data: fs.readFileSync(imageB.path).toString("base64"),
              mimeType: imageB.mimetype,
            },
          },
          {
            text: `You are an expert e-commerce art director and copywriter.
Image 1 (Image A) is the definitive DESIGN TEMPLATE (Background, Layout, Typography, Graphic Elements).
Image 2 (Image B) is the Target Product.

Here is the EXACT previous image generation prompt we used:
---
${previousPrompt}
---

The user has requested the following modification to the generated result:
"${userInstruction}"

Your task:
Update the previous image generation prompt based on the user's request, but DO NOT rewrite the entire prompt.
You MUST preserve the core instructions, the reference to "the LEFT part" as the design template, and the reference to the product.

- If the user complains about "readability", "가독성", or asks to make the text clearer: DO NOT change the layout or product instructions. ONLY add a strong instruction about improving text contrast, adding a text background box, or making the text stand out clearly against the background. Keep the exact same Korean copy unless they asked to change it.
- If the user complains that the main copy and sub-copy feel separate/disconnected or don't match, or asks to make the text length/character counts match the reference, or generally when editing the text content:
  1. Revise the Korean copy so that the Main Copy and Sub-copy are highly coherent, integrated, and complement each other as a unified, natural marketing message (they must belong to the same narrative theme/concept).
  2. Analyze the Reference Image (the LEFT part) and count the exact number of characters (Korean syllables, including spaces) in each corresponding text block. Ensure the newly generated/modified Korean copy has EXACTLY the same number of characters/syllables as the reference text, or within +/- 1 character.
- If the user asks to change the text content: Only change the Korean text part while keeping the character counts matching the reference as closely as possible.
- If the user asks to change the background or props: Only modify that specific part.
- If they provided extra images, they will be sent to the image model to the right.

CRITICAL: Keep the overall mechanism identical to the previous prompt. Only apply surgical edits.

IMPORTANT: When rewriting any text instructions, you MUST enclose the exact Korean text to be rendered in double quotes (e.g. "가볍고 편안한 착용감") to prevent typos or hallucination by the image model.

IMPORTANT: The image generation model will receive a SINGLE combined image. In your output prompt, DO NOT use terms like "Image A" or "Image B" or "Image 1" or "Image 2". 
Instead, refer to them as:
- "the LEFT part" (the design template)
- ${hasExtra ? '"the MIDDLE part"' : '"the RIGHT part"'} (the target product)${hasExtra ? '\n- the subsequent parts on the right (e.g., "the RIGHT part(s)") are the extra reference images to guide the modification' : ""}

Provide ONLY the final updated generation prompt string. Do not include markdown blocks.`,
          },
        ];

        if (hasExtra) {
          promptParts.push({
            text: `Note: The user also attached ${extraImages.length} new reference image(s) for this modification.`,
          });
          extraImages.forEach((img) => {
            promptParts.push({
              inlineData: {
                data: fs.readFileSync(img.path).toString("base64"),
                mimeType: img.mimetype,
              },
            });
          });
        }

        const editStartTime = Date.now();
        
        try {
          newPromptResponse = await generateContentWithRetry(client, {
            model: "gemini-2.5-flash",
            contents: { parts: promptParts },
            config: {
              httpOptions: { timeout: 45000 },
              safetySettings: [
                {
                  category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_HARASSMENT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
              ],
            },
          });
        } catch (error: any) {
          console.error("Gemini API Error (Edit Analyze):", error.message);
          throw new Error(`수정 프롬프트 분석 실패: ${error.message}`);
        }

        let updatedPrompt = "";
        try {
          if (newPromptResponse && newPromptResponse.text) {
            updatedPrompt = newPromptResponse.text.replace(/```[a-z]*\n/gi, "").replace(/```/gi, "").trim();
          } else {
            let reason = "텍스트 모델에서 결과가 반환되지 않았습니다.";
            if (newPromptResponse.candidates?.[0]?.finishReason) {
              reason = `생성 중단됨 (사유: ${newPromptResponse.candidates[0].finishReason})`;
            }
            if (newPromptResponse.promptFeedback?.blockReason) {
              reason = `프롬프트 차단됨 (사유: ${newPromptResponse.promptFeedback.blockReason})`;
            }
            throw new Error(`분석 실패: ${reason}`);
          }
        } catch (e: any) {
          console.error("Text extraction failed:", e);
          throw new Error(e.message || "Text extraction failed");
        }

        console.log("Updated prompt:", updatedPrompt);

        clearInterval(keepAlive);
        safeWrite(res, JSON.stringify({ prompt: updatedPrompt }));
        try { res.end(); } catch (e) {}
      } catch (e: any) {
        console.error("Error during edit-prompt:", e.message);
        clearInterval(keepAlive);
        safeWrite(res, JSON.stringify({ error: e.message || "Error during prompt editing" }));
        try { res.end(); } catch (e) {}
      } finally {
        cleanupFiles(req);
      }
    }
  );

  // API Route 3.5: Render edited image
  app.post(
    "/api/edit-render",
    upload.fields([
      { name: "imageA", maxCount: 1 },
      { name: "imageB", maxCount: 1 },
      { name: "extraImage", maxCount: 10 },
    ]),
    async (req, res) => {
      const keepAlive = startKeepAlive(req, res);
      
      try {
        const files =
          (req.files as { [fieldname: string]: Express.Multer.File[] }) || {};
        const imageA = files["imageA"]?.[0];
        const imageB = files["imageB"]?.[0];
        const extraImages = files["extraImage"] || [];
        const updatedPrompt = req.body.prompt;

        if (!imageA || !imageB || !updatedPrompt) {
          throw new Error("Images and prompt are required.");
        }

        const unsupportedFormat = [imageA, imageB, ...extraImages].find(img => img && (img.mimetype.includes('heic') || img.mimetype.includes('heif')));
        if (unsupportedFormat) {
          throw new Error("지원하지 않는 이미지 형식입니다 (HEIC 등). 다른 이미지를 사용해주세요.");
        }

        const client = getAiClient();

        let imageResponse;
        const hasExtra = extraImages.length > 0;
        let renderParts: any[] = [];
        
        const imagesToCombine = [imageA, imageB, ...extraImages];
        const combinedImage = await combineImages(imagesToCombine);
        renderParts.push({
          inlineData: {
            data: combinedImage.buffer.toString("base64"),
            mimeType: combinedImage.mimeType,
          },
        });

        renderParts.push({
          text: `Create a new e-commerce detail page image.
The provided input image contains multiple images combined side-by-side.
- LEFT part is the definitive DESIGN TEMPLATE (Background, Layout, Typography, Graphic Elements).
- ${hasExtra ? 'MIDDLE part' : 'RIGHT part'} is the TARGET PRODUCT to be placed into the template.
${hasExtra ? "- subsequent parts on the right are the Extra Images (Additional references for user's modification request)." : ""}

CRITICAL RULES:
1. COMPLETE DESIGN OVERRIDE (USE LEFT PART): The generated image MUST look like an EXACT STRUCTURAL CLONE of the LEFT part. You MUST keep every single UI element, review box, divider, star rating, badge, background pattern, and layout block from the LEFT part. DO NOT copy the layout or background of the ${hasExtra ? 'MIDDLE' : 'RIGHT'} part.
2. EXACT PRODUCT CLONE (USE TARGET PRODUCT IMAGE): You MUST copy the product from the target product image EXACTLY as it is. DO NOT alter its shape, color, branding, labels, text on the product, or any physical details. DO NOT generate a similar product; it must be 100% IDENTICAL to the product shown in the target product image part.
3. EXTREME TYPOGRAPHY MATCHING: The generated Korean text MUST perfectly match the color, font, and GRAPHIC STYLE of the text in the LEFT part.
4. EXTREMELY MINIMAL TEXT: DO NOT hallucinate extra text. Only write the exact words requested. Do not fill the image with long sentences. Keep it very clean and minimal.
5. NO TYPOS ALLOWED: You MUST render the Korean text EXACTLY as specified in the prompt below, character by character. Do not introduce typos, do not hallucinate words, and do not scramble the letters.
6. NO INAPPROPRIATE PROPS: DO NOT blindly copy functional props from the LEFT part.
7. NO HUMAN MODELS FROM REFERENCE: DO NOT include any human models, faces, or people from the Reference Image (LEFT part) in the generated image. If the Target Product contains a human model, you MAY include them. Focus solely on the product and the layout.
8. FIT TO CANVAS: Ensure ALL elements fit entirely within this 9:16 generated image.
9. USER EDIT: Accurately follow the updated descriptions in the prompt below.
10. CHARACTER COUNT & COHERENCE: Render the Korean text exactly as specified in the instructions below. Note that the specified text has been designed to strictly match the syllable/character count of the Reference Image (LEFT part) and to be contextually coherent. Do not add, remove, or modify any characters.

Detailed Instructions & Copy:
${updatedPrompt}`,
        });

        try {
          imageResponse = await generateContentWithRetry(client, {
            model: "gemini-3.1-flash-image",
            contents: { parts: renderParts },
            config: {
              httpOptions: { timeout: 45000 },
              safetySettings: [
                {
                  category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
                {
                  category: HarmCategory.HARM_CATEGORY_HARASSMENT,
                  threshold: HarmBlockThreshold.BLOCK_NONE,
                },
              ],
              imageConfig: { aspectRatio: "9:16", imageSize: "1K" },
            },
          });
        } catch (error: any) {
          console.error("Gemini API Error (Edit Render):", error.message);
          throw new Error(`수정 이미지 렌더링 실패: ${error.message}`);
        }

        let generatedBase64 = null;
        let generatedText = null;
        if (imageResponse.candidates?.[0]?.content?.parts) {
          // console.log("Edit Parts:", ...);
          for (const part of imageResponse.candidates[0].content.parts) {
            if (part.inlineData) {
              generatedBase64 = part.inlineData.data;
              break;
            } else if (part.text) {
              generatedText = part.text;
            }
          }
        }

        if (!generatedBase64) {
          // console.log("Edit ImageResponse dump:", ...);
          let reason = "결과가 반환되지 않았습니다.";
          if (generatedText) {
             reason = `모델 텍스트 응답: ${generatedText}`;
          } else if (imageResponse.candidates?.[0]?.finishReason) {
            reason = `생성 중단됨 (사유: ${imageResponse.candidates[0].finishReason})`;
          }
          if (imageResponse.promptFeedback?.blockReason) {
            reason = `프롬프트 차단됨 (사유: ${imageResponse.promptFeedback.blockReason})`;
          }
          throw new Error(`이미지 생성 실패: ${reason}`);
        }

        try {
          const buffer = Buffer.from(generatedBase64, 'base64');
          const resizedBuffer = await sharp(buffer)
            .resize({ width: 780, withoutEnlargement: true })
            .jpeg({ quality: 95 })
            .toBuffer();
          generatedBase64 = resizedBuffer.toString('base64');
        } catch(err) {
          console.error("Error resizing generated edit image on server:", err);
        }

        clearInterval(keepAlive);
        safeWrite(res, 
          JSON.stringify({
            result: {
              imageBase64: `data:image/jpeg;base64,${generatedBase64}`,
              analysis: updatedPrompt,
            },
          }),
        );
        try { res.end(); } catch (e) {}
      } catch (e: any) {
        
        console.error("Error during edit:", e.message);
        clearInterval(keepAlive);
        // Let the error flow to the original user and stop saying its overload
        safeWrite(res, 
          JSON.stringify({
            error:
              e.message || "An unexpected error occurred during image editing.",
          }),
        );
        try { res.end(); } catch (e) {}
      } finally {
        clearInterval(keepAlive);
        cleanupFiles(req);
      }
    },
  );

  // API Route 4: Extract Chinese content
  app.post(
    "/api/extract-chinese",
    upload.single("image"),
    async (req, res) => {
      const keepAlive = startKeepAlive(req, res);
      
      try {
        const file = req.file;
        if (!file) {
          throw new Error("이미지가 제공되지 않았습니다.");
        }

        const client = getAiClient();
        const prompt = `You are a professional Chinese to Korean translator and e-commerce analyst.
Analyze the provided image of a Chinese e-commerce detail page.
1. Translate the main textual content (titles, bullet points, features) from Chinese to Korean.
2. Explain the overall context and what this section of the detail page is emphasizing.
Keep it concise, clear, and well-structured using markdown.`;

        const response = await generateContentWithRetry(client, {
          model: "gemini-2.5-flash",
          contents: [
            {
              role: "user",
              parts: [
                { text: prompt },
                {
                  inlineData: {
                    data: fs.readFileSync(file.path).toString("base64"),
                    mimeType: file.mimetype,
                  },
                },
              ],
            },
          ],
          config: {
            httpOptions: { timeout: 45000 },
          },
        });

        clearInterval(keepAlive);
        if (response.text) {
          safeWrite(res, JSON.stringify({ result: response.text }));
        } else {
          throw new Error("No text returned from model");
        }
        try { res.end(); } catch (e) {}
      } catch (err: any) {
        
        console.error("Error in extract-chinese:", err.message);
        clearInterval(keepAlive);
        safeWrite(res, JSON.stringify({ error: err.message || "추출 중 오류가 발생했습니다." }));
        try { res.end(); } catch (e) {}
      } finally {
        clearInterval(keepAlive);
        cleanupFiles(req);
      }
    }
  );

  app.use(
    (
      err: any,
      req: express.Request,
      res: express.Response,
      next: express.NextFunction,
    ) => {
      console.error("Global express error:", err);
      res
        .status(err.status || 500)
        .json({ error: err.message || "Internal Server Error" });
    },
  );

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  const server = app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
  server.timeout = 0;
  server.keepAliveTimeout = 0;
}

startServer();
