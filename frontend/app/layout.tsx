import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "Letty",
  description:
    "Import Letterboxd history and get calibrated film recommendations.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html className="min-h-full scroll-smooth" lang="en">
      <body className="min-h-full bg-background font-sans text-ink antialiased [text-rendering:optimizeLegibility] selection:bg-accent-light selection:text-ink dark:selection:bg-[#354437] dark:selection:text-ink">
        {children}
      </body>
    </html>
  );
}
