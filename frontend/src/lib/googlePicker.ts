"use client";

import { GoogleDrivePickerConfig } from "./types";

declare global {
  interface Window {
    gapi?: any;
    google?: any;
  }
}

let gapiScriptPromise: Promise<void> | null = null;

function loadGoogleApiScript(): Promise<void> {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("Google Picker requires a browser environment."));
  }
  if (window.gapi && window.google?.picker) {
    return Promise.resolve();
  }
  if (gapiScriptPromise) return gapiScriptPromise;

  gapiScriptPromise = new Promise<void>((resolve, reject) => {
    const existing = document.querySelector<HTMLScriptElement>(
      'script[src="https://apis.google.com/js/api.js"]'
    );
    if (existing && window.gapi) {
      window.gapi.load("picker", { callback: resolve, onerror: reject });
      return;
    }
    const script = document.createElement("script");
    script.src = "https://apis.google.com/js/api.js";
    script.async = true;
    script.defer = true;
    script.onload = () => {
      if (!window.gapi) {
        reject(new Error("Google API client failed to load."));
        return;
      }
      window.gapi.load("picker", {
        callback: () => resolve(),
        onerror: () => reject(new Error("Google Picker library failed to initialize.")),
      });
    };
    script.onerror = () => {
      gapiScriptPromise = null;
      script.remove();
      reject(new Error("Failed to load Google Picker script."));
    };
    document.head.appendChild(script);
  }).catch((err) => {
    gapiScriptPromise = null;
    throw err;
  });

  return gapiScriptPromise;
}

export interface PickedDriveFile {
  id: string;
  name: string;
  mimeType: string;
}

/**
 * Open the official Google Picker modal using the authenticated user's short-lived OAuth token.
 */
export async function openGoogleDrivePicker(
  config: GoogleDrivePickerConfig
): Promise<PickedDriveFile[]> {
  if (!config.enabled || !config.access_token || !config.developer_key) {
    throw new Error(config.reason || "Google Picker is not configured.");
  }

  await loadGoogleApiScript();
  const pickerApi = window.google?.picker;
  if (!pickerApi) {
    throw new Error("Google Picker SDK is unavailable.");
  }

  return new Promise<PickedDriveFile[]>((resolve, reject) => {
    try {
      const docsView = new pickerApi.DocsView()
        .setIncludeFolders(true)
        .setSelectFolderEnabled(false)
        .setMimeTypes(
          [
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "text/csv",
            "text/plain",
            "text/markdown",
            "application/vnd.google-apps.document",
            "application/vnd.google-apps.spreadsheet",
          ].join(",")
        );

      const builder = new pickerApi.PickerBuilder()
        .addView(docsView)
        .addView(pickerApi.ViewId.RECENTLY_PICKED)
        .enableFeature(pickerApi.Feature.MULTISELECT_ENABLED)
        .enableFeature(pickerApi.Feature.SUPPORT_DRIVES)
        .setOAuthToken(config.access_token)
        .setDeveloperKey(config.developer_key)
        .setTitle("Select documents for Ragvion knowledge indexing")
        .setCallback((data: any) => {
          if (data.action === pickerApi.Action.PICKED) {
            const docs: PickedDriveFile[] = (data.docs || []).map((d: any) => ({
              id: String(d.id),
              name: String(d.name || d.id),
              mimeType: String(d.mimeType || ""),
            }));
            resolve(docs);
          } else if (data.action === pickerApi.Action.CANCEL) {
            resolve([]);
          }
        });

      if (config.app_id) {
        builder.setAppId(config.app_id);
      }

      const picker = builder.build();
      picker.setVisible(true);
    } catch (err) {
      reject(err);
    }
  });
}
