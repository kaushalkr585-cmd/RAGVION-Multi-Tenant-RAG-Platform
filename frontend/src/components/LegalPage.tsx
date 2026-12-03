import Link from "next/link";
import type { ReactNode } from "react";
import { RagvionLogo } from "@/components/shared/RagvionLogo";

type LegalPageProps = {
  title: string;
  intro: string;
  children: ReactNode;
};

export function LegalPage({ title, intro, children }: LegalPageProps) {
  return (
    <main className="min-h-[100dvh] bg-alabaster text-ink px-5 py-8 sm:px-8 sm:py-12">
      <div className="mx-auto w-full max-w-3xl">
        <header className="flex items-center justify-between gap-4 border-b border-[var(--border-subtle)] pb-5">
          <Link href="/" aria-label="Ragvion home" className="inline-flex items-center hover:opacity-80 transition-opacity">
            <RagvionLogo showWordmark />
          </Link>
          <Link href="/" className="text-sm text-secondary hover:text-ink underline underline-offset-4">
            Back to Ragvion
          </Link>
        </header>

        <article className="py-10 sm:py-14">
          <p className="mb-3 text-xs font-medium uppercase tracking-[0.16em] text-muted">Ragvion · Legal</p>
          <h1 className="font-serif text-4xl leading-tight tracking-tight text-ink sm:text-5xl">{title}</h1>
          <p className="mt-5 max-w-2xl text-base leading-7 text-secondary">{intro}</p>
          <p className="mt-4 text-xs text-muted">Last updated: December 4, 2026</p>

          <div className="legal-copy mt-10 space-y-9 border-t border-[var(--border-subtle)] pt-8">
            {children}
          </div>
        </article>

        <footer className="flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-[var(--border-subtle)] py-5 text-sm text-secondary">
          <Link href="/privacy" className="hover:text-ink underline underline-offset-4">Privacy Policy</Link>
          <Link href="/terms" className="hover:text-ink underline underline-offset-4">Terms of Service</Link>
          <a href="mailto:kaushalkr.585@gmail.com" className="hover:text-ink underline underline-offset-4">Contact</a>
        </footer>
      </div>
    </main>
  );
}

export function LegalSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-3">
      <h2 className="font-serif text-2xl text-ink">{title}</h2>
      <div className="space-y-3 text-[15px] leading-7 text-secondary [&_a]:text-ink [&_a]:underline [&_a]:underline-offset-4 [&_li]:ml-5 [&_li]:list-disc [&_ul]:space-y-2">
        {children}
      </div>
    </section>
  );
}
