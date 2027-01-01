import type { Metadata, Viewport } from "next";
import { ThemeProvider } from "@/components/ThemeProvider";
import { ACCENT_INIT_SCRIPT } from "@/lib/accent";
import { THEME_INIT_SCRIPT } from "@/lib/theme";
import "katex/dist/katex.min.css";
import "./globals.css";

// Apply external font CSS as it arrives, without holding up the first paint.
const FONT_INIT_SCRIPT = `
  document.querySelectorAll("link[data-ragvion-font]").forEach(function (link) {
    function activate() { link.media = "all"; }
    if (link.sheet) activate();
    else link.addEventListener("load", activate, { once: true });
  });
`;

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  interactiveWidget: "resizes-content",
};

export const metadata: Metadata = {
  title: "Ragvion",
  description:
    "Enterprise Production RAG Platform with Hybrid Retrieval, Inline Citations, Guardrails, RAGAS Evaluation, and Langfuse Observability.",
  verification: {
    google: "uQKzMMZ0vvEaNe--U2bhnSME031lyyJnM_W5wfsiFTE",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
    >
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,300..600,0..1,-50..200&icon_names=add,archive,arrow_back,arrow_downward,arrow_upward,attach_file,cable,cancel,chat,check,check_circle,chevron_left,chevron_right,close,code,content_copy,dark_mode,delete,description,download,edit,error,expand_less,expand_more,folder,insert_drive_file,key,light_mode,lock,login,logout,mail,menu,monitoring,more_horiz,open_in_new,palette,pause,person,person_add,photo_camera,play_arrow,progress_activity,push_pin,radio_button_checked,refresh,remove,right_panel_open,search,settings,shield,stop,swap_horiz,sync,table_view,task_alt,thumb_down,thumb_up,tune,unarchive,unfold_more,upload,view_sidebar,visibility,visibility_off,warning&display=block"
          rel="stylesheet"
          data-ragvion-font="icons"
          media="print"
          suppressHydrationWarning
        />
        <link
          href="https://fonts.googleapis.com/css2?family=Instrument+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400;1,500&family=Newsreader:ital,opsz,wght@0,6..72,300;0,6..72,400;0,6..72,500;1,6..72,400&family=Source+Serif+4:ital,opsz,wght@0,8..60,300;0,8..60,400;0,8..60,500;0,8..60,600;1,8..60,400&family=JetBrains+Mono:wght@400;500;600&display=swap"
          rel="stylesheet"
          data-ragvion-font="text"
          media="print"
          suppressHydrationWarning
        />
        <script
          dangerouslySetInnerHTML={{
            __html: `${THEME_INIT_SCRIPT}${ACCENT_INIT_SCRIPT}${FONT_INIT_SCRIPT}`,
          }}
        />
      </head>
      <body className="font-sans sunlit-canvas text-ink">
        <div className="sunlit-shadows" aria-hidden="true" />
        {/* Delicate Botanical Sunlit Leaf Silhouette */}
        <svg
          aria-hidden="true"
          className="fixed -top-12 -right-12 w-[55vw] max-w-[680px] h-[75vh] pointer-events-none opacity-[0.06] blur-[22px] z-0"
          style={{ width: "55vw", maxWidth: "680px", height: "75vh", opacity: 0.06, pointerEvents: "none" }}
          viewBox="0 0 400 400"
          fill="none"
        >
          <path d="M290 -20 C240 60, 210 150, 260 230 C300 180, 350 90, 290 -20Z" fill="#1F1F1D" />
          <path d="M360 30 C280 90, 220 190, 210 290 C280 250, 360 150, 360 30Z" fill="#1F1F1D" />
          <path d="M410 140 C310 160, 240 240, 200 340 C290 320, 380 230, 410 140Z" fill="#1F1F1D" />
        </svg>
        <ThemeProvider>
          <div className="relative z-10 min-h-[100dvh] flex flex-col">{children}</div>
        </ThemeProvider>
      </body>
    </html>
  );
}
