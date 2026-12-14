export const api = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8108";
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
  raw: string;
  html: string;
};
export type Job = {
  id: string;
  name: string;
  language: keyof typeof languages;
  status: string;
  version: number;
  turns: Turn[];
  cleaned: boolean;
};
export async function request(path: string, options?: RequestInit) {
  const response = await fetch(api + "/jobs" + path, options);
  if (!response.ok)
    throw Error((await response.json()).detail || "Request failed");
  return response.json();
}
