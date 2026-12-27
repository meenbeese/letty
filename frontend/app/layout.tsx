import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Letty",
  description: "Import Letterboxd history and get calibrated film recommendations.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
