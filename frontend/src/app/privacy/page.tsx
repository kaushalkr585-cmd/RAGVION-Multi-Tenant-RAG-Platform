import type { Metadata } from "next";
import { LegalPage, LegalSection } from "@/components/LegalPage";

export const metadata: Metadata = {
  title: "Privacy Policy | Ragvion",
  description: "How Ragvion handles account, conversation, and Google Drive data.",
};

export default function PrivacyPolicyPage() {
  return (
    <LegalPage
      title="Privacy Policy"
      intro="This policy explains what Ragvion processes when you use the service, including when you connect Google Drive."
    >
      <LegalSection title="Information Ragvion processes">
        <p>Ragvion processes account details such as your name, email address, profile image, and sign-in/session information. It also stores conversations, workspace settings, uploaded or imported document names and content, document chunks, embeddings, source references, and feedback that you submit.</p>
      </LegalSection>

      <LegalSection title="Google Drive access">
        <p>If you connect Google Drive, Ragvion requests permission to view and download files in the connected Google account. This permission can cover all files in that Drive. Ragvion uses it to let you browse and select files for import or synchronization. For files you import, Ragvion downloads or exports their contents, then stores the imported copy and derived text, chunks, and embeddings in your Ragvion workspace so you can search and ask questions about them. Ragvion does not change or delete files in your Google Drive.</p>
        <p>Ragvion stores Google OAuth access and refresh tokens in encrypted form in its application database and uses them to provide the Drive connection and sync features you request. You can disconnect Google Drive in Ragvion settings; this revokes access where possible and removes the stored tokens. Disconnecting does not delete document copies already imported into Ragvion. Delete those documents separately from your workspace.</p>
        <p>Ragvion&apos;s use and transfer to any other app of information received from Google APIs will adhere to the <a href="https://developers.google.com/terms/api-services-user-data-policy" target="_blank" rel="noreferrer">Google API Services User Data Policy</a>, including the Limited Use requirements.</p>
      </LegalSection>

      <LegalSection title="How information is used">
        <ul>
          <li>To authenticate you and provide account, workspace, chat, document import, search, and synchronization features.</li>
          <li>To index imported documents and retrieve relevant excerpts for answers you request.</li>
          <li>To send prompts and relevant document excerpts to the configured language-model provider to generate responses. The current default provider is Groq; deployment configuration may differ.</li>
          <li>To store document vectors and retrieval data in the configured vector database (Qdrant in the current application configuration).</li>
          <li>To monitor service operation and answer quality. If live observability is enabled, Ragvion may send trace and usage data to the configured Langfuse service. Ragvion applies automated masking to common personal identifiers in telemetry, but automated masking may not catch every sensitive detail.</li>
          <li>To protect the service, troubleshoot errors, and respond to support requests.</li>
        </ul>
      </LegalSection>

      <LegalSection title="When information is shared">
        <p>Ragvion shares information needed to operate the features you use with its configured service providers: Google APIs for Drive; Groq, the current default language-model provider, or another provider selected in the deployment; Qdrant for vector search; Langfuse for observability when live tracing is enabled; and the hosting and database providers configured by the operator. Optional evaluation runs may use the configured NVIDIA service. These providers process information under their own terms and privacy practices. Ragvion does not sell Google user data or use it for advertising.</p>
        <p>Ragvion does not make your workspace documents available to other Ragvion users. Retrieval and document records are scoped to the account and workspace that own them.</p>
      </LegalSection>

      <LegalSection title="Storage and deletion">
        <p>Imported document copies, extracted text, chunks, and search indexes remain in your workspace until you delete the document, delete its workspace, or delete your Ragvion account. Conversation records remain until you delete them or your account. You can disconnect Google Drive at any time; imported documents are retained until separately deleted.</p>
        <p>Account deletion removes account records, purges associated document indexes, and removes stored document files where cleanup succeeds. Copies held temporarily in infrastructure backups may persist until those backups are rotated according to the relevant provider’s retention cycle.</p>
      </LegalSection>

      <LegalSection title="Security">
        <p>Ragvion uses account authentication, workspace ownership checks, encrypted storage for Google OAuth tokens, and access controls intended to protect stored information. No internet service can guarantee absolute security; protect your credentials and avoid sending secrets you do not want processed by the providers needed to answer your request.</p>
      </LegalSection>

      <LegalSection title="Your choices and contact">
        <p>You can disconnect Google Drive, delete imported documents and conversations, or delete your account using the controls available in Ragvion. You may also revoke Ragvion’s access from your Google Account’s third-party connections. For privacy questions or requests, contact <a href="mailto:kaushalkr.585@gmail.com">kaushalkr.585@gmail.com</a>.</p>
      </LegalSection>

      <LegalSection title="Changes to this policy">
        <p>Ragvion may update this policy as the service changes. The latest version will be published on this page with its updated date.</p>
      </LegalSection>
    </LegalPage>
  );
}
