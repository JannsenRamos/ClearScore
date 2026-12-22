import type { Metadata } from "next";
import { Archivo_Narrow, Courier_Prime, Public_Sans } from "next/font/google";
import "./globals.css";

const label = Archivo_Narrow({ variable: "--f-label", subsets: ["latin"], weight: ["500", "700"] });
const typed = Courier_Prime({ variable: "--f-typed", subsets: ["latin"], weight: ["400", "700"] });
const read = Public_Sans({ variable: "--f-read", subsets: ["latin"], weight: ["400", "600", "800"] });

export const metadata: Metadata = {
  title: "ClearScore — model report",
  description:
    "Case study: a calibrated LightGBM credit-default model, validated on 61,503 held-out applicants.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${label.variable} ${typed.variable} ${read.variable}`}>
      <body>{children}</body>
    </html>
  );
}
