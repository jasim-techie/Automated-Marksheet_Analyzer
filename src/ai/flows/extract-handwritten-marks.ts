
"use server"

/**
 * @fileOverview Extracts handwritten marks and RRN from an image of a marksheet.
 *
 * - extractHandwrittenMarks - A function to extract marks and RRN from a marksheet image.
 * - ExtractHandwrittenMarksInput - The input type for the extractHandwrittenMarks function.
 * - ExtractHandwrittenMarksOutput - The output type for the extractHandwrittenMarks function.
 */

import { ai } from "@/ai/ai-instance"
import { z } from "genkit"

const ExtractHandwrittenMarksInputSchema = z.object({
  photoUrl: z.string().describe("The URL of the marksheet image."),
})
export type ExtractHandwrittenMarksInput = z.infer<typeof ExtractHandwrittenMarksInputSchema>

const ExtractHandwrittenMarksOutputSchema = z.object({
  rollNumber: z.string().describe("The Roll Registration Number (RRN) of the student."),
  name: z.string().describe("The name of the student."),
  courseCode: z.string().describe("The course code of the marksheet."),
  marks: z
    .array(
      z.object({
        questionNumber: z.string().describe("The question number."),
        mark: z.string().describe("The mark obtained for the question."),
      }),
    )
    .describe("An array of marks for each question."),
  totalMarks: z.string().describe("The total marks obtained by the student."),
})
export type ExtractHandwrittenMarksOutput = z.infer<typeof ExtractHandwrittenMarksOutputSchema>

export async function extractHandwrittenMarks(
  input: ExtractHandwrittenMarksInput,
): Promise<ExtractHandwrittenMarksOutput> {
  return extractHandwrittenMarksFlow(input)
}

const extractMarksPrompt = ai.definePrompt({
  name: "extractMarksPrompt",
  model: 'googleai/gemini-2.5-flash',
  input: {
    schema: z.object({
      photoUrl: z.string().describe("The URL of the marksheet image."),
    }),
  },
  output: {
    schema: z.object({
      rollNumber: z.string().describe("The Roll Registration Number (RRN) of the student."),
      name: z.string().describe("The name of the student."),
      courseCode: z.string().describe("The course code of the marksheet."),
      marks: z.array(
        z.object({
          questionNumber: z.string().describe("The question number."),
          mark: z.string().describe("The mark obtained for the question."),
        }),
      ),
      totalMarks: z.string().describe("The total marks obtained by the student."),
    }),
  },
  prompt: `You are an AI expert in extracting data from mark sheets.

You will be given an image of a mark sheet. Extract the roll number, student name, course code, marks for each question, and the total marks.

Question numbers can appear in various formats like "1", "Q2", "6a(i)", "11A", "12b(iii)", etc.
- For simple numeric questions (e.g., "1", "2"), extract the number as the question identifier.
- For questions with parts (e.g., "6 a i", "6a(i)"), standardize them to a format like "6a(i)".
- For questions like "11A", "12C", extract them as they appear.

Ensure all extracted marks are associated with their precise question identifiers.

Marksheet Image: {{media url=photoUrl}}

Output the result in JSON format, including:
- rollNumber (string)
- name (string)
- courseCode (string)
- marks (an array of objects, each with questionNumber (string) and mark (string))
- totalMarks (string)

Do not provide any additional explanation or commentary outside the JSON output.
`,
})

const extractHandwrittenMarksFlow = ai.defineFlow(
  {
    name: "extractHandwrittenMarksFlow",
    inputSchema: ExtractHandwrittenMarksInputSchema,
    outputSchema: ExtractHandwrittenMarksOutputSchema,
  },
  async (input) => {
    try {
        const { output } = await extractMarksPrompt(input)
        return output!
    } catch (error: any) {
        console.error("AI marks extraction failed:", error);
        throw new Error("MARK_EXTRACTION_FAILED");
    }
  },
)
