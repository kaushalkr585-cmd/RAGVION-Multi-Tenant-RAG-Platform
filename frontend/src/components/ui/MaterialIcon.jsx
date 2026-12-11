import React from "react";

const TAILWIND_SPACING_TO_PX = 4;

function getSizeFromClasses(className = "") {
  for (const token of className.split(/\s+/)) {
    // Responsive size variants remain handled by the existing CSS classes.
    if (token.includes(":")) continue;

    const match = /^(?:w|h)-(\d+(?:\.\d+)?|\[(\d+(?:\.\d+)?)(px|rem)\])$/.exec(token);
    if (!match) continue;

    if (match[2]) {
      const value = Number(match[2]);
      return match[3] === "rem" ? value * 16 : value;
    }

    return Number(match[1]) * TAILWIND_SPACING_TO_PX;
  }

  return undefined;
}

export const MaterialIcon = React.forwardRef(function MaterialIcon(
  {
    name,
    size,
    fill,
    weight,
    grade,
    className = "",
    title,
    style,
    role,
    "aria-label": ariaLabel,
    "aria-hidden": ariaHidden,
    ...rest
  },
  ref,
) {
  const hasFontSizeUtility = /(?:^|\s)(?:[a-z0-9-]+:)*text-(?:xs|sm|base|lg|xl|\d+xl|\[\d+(?:\.\d+)?(?:px|rem)\])(?:\s|$)/.test(
    className,
  );
  const resolvedSize =
    size ??
    (hasFontSizeUtility ? undefined : getSizeFromClasses(className)) ??
    (hasFontSizeUtility ? undefined : 20);
  const resolvedFill = fill ?? (className.split(/\s+/).includes("fill-current") ? 1 : 0);
  const resolvedWeight = weight ?? (className.includes("stroke-[2.2]") ? 500 : 400);
  const resolvedGrade = grade ?? 0;
  const accessibleLabel = ariaLabel ?? title;

  return (
    <span
      {...rest}
      ref={ref}
      className={`material-symbols-outlined inline-flex items-center justify-center shrink-0 overflow-hidden leading-none select-none no-underline ${className}`.trim()}
      role={role ?? (accessibleLabel ? "img" : undefined)}
      aria-label={accessibleLabel}
      aria-hidden={ariaHidden ?? (accessibleLabel ? undefined : true)}
      title={title}
      style={{
        fontSize:
          resolvedSize === undefined
            ? undefined
            : typeof resolvedSize === "number"
              ? `${resolvedSize}px`
              : resolvedSize,
        width:
          resolvedSize === undefined
            ? undefined
            : typeof resolvedSize === "number"
              ? `${resolvedSize}px`
              : resolvedSize,
        height:
          resolvedSize === undefined
            ? undefined
            : typeof resolvedSize === "number"
              ? `${resolvedSize}px`
              : resolvedSize,
        fontVariationSettings: `"FILL" ${resolvedFill}, "wght" ${resolvedWeight}, "GRAD" ${resolvedGrade}, "opsz" 24`,
        fontFeatureSettings: '"liga"',
        textDecoration: "none",
        userSelect: "none",
        ...style,
      }}
    >
      {name}
    </span>
  );
});

MaterialIcon.displayName = "MaterialIcon";

export default MaterialIcon;
