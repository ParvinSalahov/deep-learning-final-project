import type { Metadata } from "next";
import "@fontsource-variable/dm-sans";
import "@fontsource-variable/playfair-display";
import "@fontsource-variable/playfair-display/wght-italic.css";
import "./globals.css";
import { Store } from "./store";

export const metadata: Metadata = {
  title: { default: "ÉLAN · Shop the collection", template: "%s · ÉLAN" },
  description:
    "Explore the ÉLAN fashion collection, save your favorites and compare personalized recommendations.",
  icons: { icon: "/mark.svg" },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <Store>{children}</Store>
      </body>
    </html>
  );
}
