import SwiftUI

struct BrowserPermissionApprovalView: View {
    let request: BrowserPermissionApprovalRequest
    let onAllowOnce: () -> BrowserPermissionApprovalActionResult
    let onAlwaysAllow: () -> BrowserPermissionApprovalActionResult
    let onDeny: () -> Void

    @State private var refusal: BrowserPermissionGrantResult?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "globe")
                    .foregroundStyle(.appAccent)
                Text(ToolPresentation.resolve(request.toolName).localizedLabel)
                    .themedFont(.small, weight: .medium)
                Text(verbatim: request.origin.canonicalString)
                    .themedFont(.tiny, systemDesign: .monospaced)
                    .textSelection(.enabled)
            }
            .lineLimit(1)
            .help(request.origin.canonicalString)

            Text("This action requires your confirmation to execute.", bundle: .module)
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
            Text("Site grants match exact HTTP(S) origins and are limited to 256 per project. Actions ask by default.", bundle: .module)
                .themedFont(.tiny)
                .foregroundStyle(.appSecondary)

            HStack(spacing: 8) {
                Button {
                    handle(onAllowOnce())
                } label: {
                    Text("Approve Once", bundle: .module)
                }
                .appAction(.primary)

                Button {
                    handle(onAlwaysAllow())
                } label: {
                    Text("Always Allow", bundle: .module)
                }
                .buttonStyle(AppBezelButtonStyle())

                Button(role: .cancel, action: onDeny) {
                    Text("Deny", bundle: .module)
                }
                .buttonStyle(AppBezelButtonStyle())
            }

            if let refusal {
                if refusal == .limitReached {
                    Text("Project limit reached (256 origins). Remove one before adding another.", bundle: .module)
                        .themedFont(.tiny)
                        .foregroundStyle(AppAttention.color)
                } else if refusal == .invalidOrigin {
                    Text("Enter a valid HTTP(S) origin.", bundle: .module)
                        .themedFont(.tiny)
                        .foregroundStyle(AppAttention.color)
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.appElevated, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
    }

    private func handle(_ result: BrowserPermissionApprovalActionResult) {
        switch result {
        case .approved, .unavailable:
            refusal = nil
        case .grantRefused(let grantResult):
            refusal = grantResult
        }
    }
}
