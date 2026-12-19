"use client";

import React from "react";
import { AlertCircle } from "@/components/icons";

interface ErrorBoundaryProps {
  sectionName?: string;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

/**
 * Isolated React Error Boundary preventing component render crashes
 * from white-screening the entire Ragvion workspace.
 */
export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || "Unexpected rendering error.",
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error(`[ErrorBoundary:${this.props.sectionName || "view"}]`, error, info?.componentStack);
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: "" });
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="m-6 rounded-2xl border border-red-500/25 bg-red-500/[0.05] p-6 text-ink max-w-xl mx-auto"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-red-500 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="min-w-0 flex-1 space-y-2">
              <h2 className="text-sm font-semibold m-0">
                {this.props.sectionName
                  ? `${this.props.sectionName} ran into an unexpected error`
                  : "This view ran into an unexpected error"}
              </h2>
              <p className="text-xs text-secondary m-0 break-words">
                {this.state.errorMessage}
              </p>
              <div className="pt-1 flex items-center gap-2">
                <button
                  type="button"
                  onClick={this.handleReset}
                  className="h-8 px-3.5 rounded-lg bg-obsidian text-alabaster text-xs font-medium cursor-pointer"
                >
                  Retry Section
                </button>
              </div>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
