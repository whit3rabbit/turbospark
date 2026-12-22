import SwiftUI

/// Card, composer and glow treatments shared by workspace panes.
///
/// The chat composer and the send button drew the app's only focus glow and
/// accent glow, each spelled inline, and every workspace card picked its own
/// radius (8, 10, 12). These are the shared spellings, so a new surface reads
/// as part of the welcome screen instead of a fourth variant. Increase
/// Contrast swaps every glow for a solid ring: a soft accent halo is exactly
/// the low-contrast cue that setting asks the app to stop relying on.
extension AppMetrics {
    /// Corner radius of a composer-style surface (the chat prompt box). A
    /// round control `composerControlSize` across, set in by `composerInset`,
    /// shares its corner.
    static let composerRadius: CGFloat = 24
    /// Gap between the composer's edge and its row of controls.
    static let composerInset: CGFloat = 8
    /// Side of a round control in the composer's row, Send included.
    static let composerControlSize: CGFloat = 32
    /// Corner radius of a message bubble.
    static let bubbleRadius: CGFloat = 20
    /// Widest a message bubble gets before its text wraps.
    static let bubbleMaxWidth: CGFloat = 560
    /// Height of a chip, pill or search field, so controls that share a row
    /// share a height.
    static let pillHeight: CGFloat = 28

    /// How far the UI font sits above the default. Never below 1, so a
    /// smaller font keeps the designed proportions. Frames that hold text
    /// and width breakpoints multiply by this so Extra Large text wraps or
    /// changes layout instead of clipping.
    static func textScale(_ theme: ResolvedAppTheme) -> CGFloat {
        max(1, theme.uiFontDescriptor.size / AppFontCatalog.defaultUISize)
    }
}

extension View {
    /// A grouped card: the raised theme surface, the theme hairline and the
    /// card radius.
    func appCardSurface(padding: CGFloat = 16) -> some View {
        modifier(AppCardSurfaceModifier(padding: padding))
    }

    /// The box a message sits in: the bubble fill, its padding, and a width
    /// cap that short text does not stretch to. Increase Contrast draws an
    /// edge, because the tint alone is too quiet there.
    func appBubbleSurface() -> some View {
        modifier(AppBubbleSurfaceModifier())
    }

    /// The side padding and shared height of a chip, pill or search field.
    /// The caller draws its own fill, so each keeps its shape.
    func appPillFrame() -> some View {
        modifier(AppPillFrameModifier())
    }

    /// The chat composer's surface: radius 24, the composer fill, a soft
    /// shadow and the focus edge while `focused`. `halo` adds the accent glow
    /// outside that edge; the chat and Humanize composers keep their
    /// original edge-only look.
    func appComposerSurface(focused: Bool, halo: Bool = true) -> some View {
        modifier(AppComposerSurfaceModifier(focused: focused, halo: halo))
    }

    /// An accent edge, and with `halo` an accent glow outside it, while
    /// `focused`, for an editor that has no native focus ring (`TextEditor`).
    /// A `TextField` keeps its system ring.
    func appFocusGlow(_ focused: Bool, radius: CGFloat = AppMetrics.controlRadius, halo: Bool = true) -> some View {
        modifier(AppFocusGlowModifier(focused: focused, radius: radius, halo: halo))
    }

    /// The accent halo under the one primary action of a surface while it
    /// can run, as the chat send button draws it.
    func appPrimaryGlow(_ active: Bool) -> some View {
        modifier(AppPrimaryGlowModifier(active: active))
    }

    /// Floating surface treatment for transient overlays, HUDs, and floating
    /// controls: Liquid Glass on macOS 26+, `.regularMaterial` on macOS 14-15,
    /// and an opaque `.appSurface` with `.appBorder` when Reduce Transparency
    /// or Increase Contrast is active.
    func appGlassSurface(
        _ shape: AppGlassShape = .rect(cornerRadius: AppMetrics.cardRadius),
        interactive: Bool = false
    ) -> some View {
        modifier(AppGlassSurfaceModifier(shape: shape, interactive: interactive))
    }
}

/// Shape options for `appGlassSurface(_:interactive:)`.
enum AppGlassShape {
    case capsule
    case rect(cornerRadius: CGFloat)
}

/// Groups sibling `.appGlassSurface` views into a single Liquid Glass
/// rendering pass on macOS 26+ while acting as a transparent passthrough on
/// earlier macOS releases and older SDKs.
struct AppGlassContainer<Content: View>: View {
    let spacing: CGFloat
    @ViewBuilder let content: () -> Content

    init(spacing: CGFloat = 12, @ViewBuilder content: @escaping () -> Content) {
        self.spacing = spacing
        self.content = content
    }

    var body: some View {
        #if compiler(>=6.2)
        if #available(macOS 26, *) {
            GlassEffectContainer(spacing: spacing) {
                content()
            }
        } else {
            content()
        }
        #else
        content()
        #endif
    }
}

private struct AppCardSurfaceModifier: ViewModifier {
    let padding: CGFloat

    func body(content: Content) -> some View {
        content
            .padding(padding)
            .background(.appSurface, in: RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                    .stroke(.appBorder, lineWidth: 1)
            )
    }
}

private struct AppBubbleSurfaceModifier: ViewModifier {
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: AppMetrics.bubbleRadius, style: .continuous)
        AppWidthCap(maxWidth: (AppMetrics.bubbleMaxWidth * AppMetrics.textScale(theme)).rounded()) {
            content
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(.appBubble, in: shape)
                .overlay {
                    if theme.isHighContrast { shape.stroke(.appBorder, lineWidth: 1) }
                }
        }
    }
}

private struct AppPillFrameModifier: ViewModifier {
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        content
            .padding(.horizontal, 10)
            .frame(minHeight: (AppMetrics.pillHeight * AppMetrics.textScale(theme)).rounded())
    }
}

/// Caps one child's width and then takes the child's own size.
/// `.frame(maxWidth:)` grows to the cap instead, so a two-word message would
/// sit in a full-width box.
struct AppWidthCap: Layout {
    let maxWidth: CGFloat

    private func capped(_ proposal: ProposedViewSize) -> ProposedViewSize {
        ProposedViewSize(width: min(proposal.width ?? maxWidth, maxWidth), height: proposal.height)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        subviews.first?.sizeThatFits(capped(proposal)) ?? .zero
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews.first?.place(at: bounds.origin, proposal: capped(proposal))
    }
}

private struct AppComposerSurfaceModifier: ViewModifier {
    let focused: Bool
    let halo: Bool
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        content
            .background {
                RoundedRectangle(cornerRadius: AppMetrics.composerRadius, style: .continuous)
                    .fill(theme.composerBackground)
                    .shadow(color: .black.opacity(theme.isDark ? 0.28 : 0.08), radius: focused ? 10 : 6, x: 0, y: 2)
            }
            .appFocusGlow(focused, radius: AppMetrics.composerRadius, halo: halo)
    }
}

private struct AppFocusGlowModifier: ViewModifier {
    let focused: Bool
    let radius: CGFloat
    let halo: Bool
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        content
            // The halo is cast by an edge drawn BEHIND the surface, not by
            // the view itself: a shadow on the view would also make any text
            // over a see-through surface glow.
            .background {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .stroke(theme.accent.opacity(0.5), lineWidth: 1)
                    .shadow(color: theme.accent.opacity(0.35), radius: 10, x: 0, y: 0)
                    .opacity(focused && halo && !theme.isHighContrast ? 1 : 0)
                    .allowsHitTesting(false)
            }
            .overlay {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .stroke(strokeColor, lineWidth: lineWidth)
                    .allowsHitTesting(false)
            }
            .tsAnimation(TSMotion.hover, value: focused)
    }

    private var strokeColor: Color {
        if theme.isHighContrast { return focused ? theme.accent : theme.border }
        return focused ? theme.focusEdge : Color.primary.opacity(theme.isDark ? 0.18 : 0.14)
    }

    private var lineWidth: CGFloat {
        if theme.isHighContrast { return focused ? 2.5 : 1.5 }
        return focused && halo ? 1.5 : 1
    }
}

private struct AppPrimaryGlowModifier: ViewModifier {
    let active: Bool
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        content
            .shadow(color: active && !theme.isHighContrast ? theme.accent.opacity(0.45) : .clear, radius: 8, x: 0, y: 2)
            .tsAnimation(TSMotion.hover, value: active)
    }
}

private struct AppGlassSurfaceModifier: ViewModifier {
    let shape: AppGlassShape
    let interactive: Bool
    @Environment(\.appTheme) private var theme

    @ViewBuilder
    func body(content: Content) -> some View {
        if theme.reduceTransparency || theme.isHighContrast {
            opaqueFallback(content)
        } else {
            #if compiler(>=6.2)
            if #available(macOS 26, *) {
                glassBody(content)
            } else {
                materialFallback(content)
            }
            #else
            materialFallback(content)
            #endif
        }
    }

    @ViewBuilder
    private func opaqueFallback(_ content: Content) -> some View {
        let strokeWidth: CGFloat = theme.isHighContrast ? 1.5 : 1
        switch shape {
        case .capsule:
            content
                .background(.appSurface, in: Capsule(style: .continuous))
                .overlay(Capsule(style: .continuous).stroke(.appBorder, lineWidth: strokeWidth))
        case .rect(let cornerRadius):
            content
                .background(.appSurface, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .stroke(.appBorder, lineWidth: strokeWidth)
                )
        }
    }

    @ViewBuilder
    private func materialFallback(_ content: Content) -> some View {
        switch shape {
        case .capsule:
            content
                .background(.regularMaterial, in: Capsule(style: .continuous))
                .overlay(Capsule(style: .continuous).stroke(.appBorder, lineWidth: 0.75))
        case .rect(let cornerRadius):
            content
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .stroke(.appBorder, lineWidth: 0.75)
                )
        }
    }

    #if compiler(>=6.2)
    @available(macOS 26, *)
    @ViewBuilder
    private func glassBody(_ content: Content) -> some View {
        let glass: Glass = interactive ? .regular.interactive() : .regular
        switch shape {
        case .capsule:
            content.glassEffect(glass, in: Capsule(style: .continuous))
        case .rect(let cornerRadius):
            content.glassEffect(glass, in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        }
    }
    #endif
}
