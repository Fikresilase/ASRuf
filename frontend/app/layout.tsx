import "@fontsource-variable/manrope";
import "./style.css";
export const metadata = { title: "ASRuf · Call transcription" };
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
