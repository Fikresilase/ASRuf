export const appHost = process.env.NEXT_PUBLIC_APP_HOST;
export const api = appHost ? "/api" : process.env.NEXT_PUBLIC_API_URL || "http://localhost:8108";
export const languages = {
  am: "Amharic",
  ar: "Arabic",
  om: "Afaan Oromo",
  ti: "Tigrinya",
  so: "Somali",
};
export type Turn = {
  speaker: string;
  start: number;
  html: string;
  translations?: Partial<Record<"am" | "en", string>>;
};
export type Job = {
  preview?: {start: number; speaker: string; text: string}[];
  enhanced?: boolean;
  id: string;
  name: string;
  language: keyof typeof languages | "en";
  status: string;
  version: number;
  turns: Turn[];
  cleaned: boolean;
};
export function sample(): Job {
  const lines = [
    "Hello. This is the support desk. How can I help you with your phone today?",
    "My phone stopped working this morning. My number is five four three two one.",
  ];
  return {
    id: "example",
    language: "en",
    name: "Sample call",
    status: "Ready",
    version: 0,
    cleaned: false,
    turns:
      JSON.parse(sessionStorage.getItem("example") || "null") ??
      lines.map((line, i) => ({
        html: "<p>" + line + "</p>",
        speaker: i ? "Customer" : "Agent",
        start: i ? 5.7 : 0,
      })),
  };
}
export async function request(path: string, options?: RequestInit) {
  const response = await fetch(api + "/jobs" + path, options);
  if (!response.ok)
    throw Error((await response.json()).detail || "Request failed");
  return response.json();
}
