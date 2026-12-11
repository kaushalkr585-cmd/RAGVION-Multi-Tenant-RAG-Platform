import React from "react";
import MaterialIcon from "./ui/MaterialIcon";

type MaterialIconProps = Omit<React.HTMLAttributes<HTMLSpanElement>, "fill"> & {
  name: string;
  size?: number | string;
  fill?: number | string;
  weight?: number | string;
  grade?: number | string;
};

const MaterialIconRenderer = MaterialIcon as unknown as React.ForwardRefExoticComponent<
  MaterialIconProps & React.RefAttributes<HTMLSpanElement>
>;

function createIcon(name: string) {
  const Icon = React.forwardRef<
    HTMLSpanElement,
    Omit<MaterialIconProps, "name">
  >((props, ref) => (
    <MaterialIconRenderer ref={ref} name={name} {...props} />
  ));
  Icon.displayName = `MaterialIcon(${name})`;
  return Icon;
}

// These ligature names are taken from Google's official Material Symbols
// Outlined codepoints list. Keep this compatibility map so existing components
// retain their current imports and interactions while the renderer changes.
export const Activity = createIcon("monitoring");
export const AdjustmentsHorizontal = createIcon("tune");
export const AlertCircle = createIcon("error");
export const AlertTriangle = createIcon("warning");
export const Archive = createIcon("archive");
export const ArchiveRestore = createIcon("unarchive");
export const ArrowDown = createIcon("arrow_downward");
export const ArrowLeft = createIcon("arrow_back");
export const ArrowLeftRight = createIcon("swap_horiz");
export const ArrowUp = createIcon("arrow_upward");
export const Camera = createIcon("photo_camera");
export const Check = createIcon("check");
export const CheckCircle2 = createIcon("check_circle");
export const ChevronDown = createIcon("expand_more");
export const ChevronLeft = createIcon("chevron_left");
export const ChevronRight = createIcon("chevron_right");
export const ChevronUp = createIcon("expand_less");
export const ChevronsUpDown = createIcon("unfold_more");
export const CircleDot = createIcon("radio_button_checked");
export const Copy = createIcon("content_copy");
export const Download = createIcon("download");
export const ExternalLink = createIcon("open_in_new");
export const Eye = createIcon("visibility");
export const EyeOff = createIcon("visibility_off");
export const File = createIcon("insert_drive_file");
export const FileCheck2 = createIcon("task_alt");
export const FileCode2 = createIcon("code");
export const FileSpreadsheet = createIcon("table_view");
export const FileText = createIcon("description");
export const Folder = createIcon("folder");
export const FolderSync = createIcon("sync");
export const KeyRound = createIcon("key");
export const Loader2 = createIcon("progress_activity");
export const Lock = createIcon("lock");
export const LogIn = createIcon("login");
export const LogOut = createIcon("logout");
export const Mail = createIcon("mail");
export const Menu = createIcon("menu");
export const MessageSquare = createIcon("chat");
export const Minus = createIcon("remove");
export const Moon = createIcon("dark_mode");
export const MoreHorizontal = createIcon("more_horiz");
export const Palette = createIcon("palette");
export const PanelLeft = createIcon("view_sidebar");
export const PanelRight = createIcon("right_panel_open");
export const Paperclip = createIcon("attach_file");
export const Pause = createIcon("pause");
export const Pencil = createIcon("edit");
export const Pin = createIcon("push_pin");
export const Play = createIcon("play_arrow");
export const Plug = createIcon("cable");
export const Plus = createIcon("add");
export const RefreshCw = createIcon("refresh");
export const RotateCcw = createIcon("refresh");
export const Search = createIcon("search");
export const Settings = createIcon("settings");
export const Shield = createIcon("shield");
export const SlidersHorizontal = createIcon("tune");
export const Square = createIcon("stop");
export const Sun = createIcon("light_mode");
export const ThumbsDown = createIcon("thumb_down");
export const ThumbsUp = createIcon("thumb_up");
export const Trash2 = createIcon("delete");
export const Upload = createIcon("upload");
export const User = createIcon("person");
export const UserPlus = createIcon("person_add");
export const X = createIcon("close");
export const XCircle = createIcon("cancel");
